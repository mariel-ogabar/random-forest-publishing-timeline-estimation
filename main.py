import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from apscheduler.schedulers.background import BackgroundScheduler

from config.feature_manifests import ALL_MODELS
from registry import registry
from src.data_ingest import fetch_real_data
from src.model_cache import LOADED_MODELS, LOADED_VERSIONS, RELOADABLE_MODELS, reload_active_models
from src.orchestrator import run_check_and_retrain_all
from src.train_candidate import train_and_validate

load_dotenv()

ML_ADMIN_TOKEN = os.environ.get("ML_ADMIN_TOKEN", "")


def verify_admin_token(x_ml_admin_token: str = Header(default="")):
    """Guards /models/train and /models/reload. Uses compare_digest to avoid
    a timing side-channel on token comparison. If ML_ADMIN_TOKEN isn't set in
    this process's environment at all, every request is refused (fail closed)
    rather than silently accepting any/no token."""
    if not ML_ADMIN_TOKEN or not secrets.compare_digest(x_ml_admin_token, ML_ADMIN_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid or missing X-ML-Admin-Token header.")


# ============================================================
# SCHEDULER (weekly retrain-check across all 9 models, per
# retrain_policy.yaml's `scheduled_check`) — started in `lifespan` below.
#
# Interval is configurable via RETRAIN_CHECK_INTERVAL_SECONDS purely so it
# can be verified locally (e.g. set to 15-30s) without waiting a real week
# for the first fire (see C6 in the rollout checklist). Production should
# leave this unset, which keeps the default weekly cadence.
# ============================================================

logger = logging.getLogger("ml_scheduler")

scheduler = BackgroundScheduler()

RETRAIN_CHECK_INTERVAL_SECONDS = int(
    os.environ.get("RETRAIN_CHECK_INTERVAL_SECONDS", 7 * 24 * 3600)
)


def _scheduled_retrain_job():
    logger.info("Scheduled retrain check firing...")
    results = run_check_and_retrain_all()
    reload_active_models()  # pick up anything the run just activated
    summary = ", ".join(f"{r['model']}={r['action']}" for r in results)
    logger.info(f"Scheduled retrain check complete: {summary}")
    return results


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fix: sync in-memory models from the registry's ACTIVE rows on every
    # startup, not just after a training run. Without this, a process
    # restart (crash, redeploy, --reload picking up a code change) silently
    # reverted every reloadable model back to whatever sat at its old
    # hardcoded static path -- completely disconnected from the registry --
    # while /models/status kept reporting the registry's (correct) active
    # version regardless. This is exactly the gap that let /predict-*-early
    # serve a stale model even though the registry already showed a newer
    # ACTIVE version.
    startup_reload = reload_active_models()
    logger.info(f"Startup model sync from registry: {startup_reload}")

    scheduler.add_job(
        _scheduled_retrain_job,
        trigger="interval",
        seconds=RETRAIN_CHECK_INTERVAL_SECONDS,
        id="weekly_retrain_check",
        replace_existing=True,
    )
    scheduler.start()
    logger.info(
        f"Scheduler started — retrain check every {RETRAIN_CHECK_INTERVAL_SECONDS}s "
        f"(next run: {scheduler.get_job('weekly_retrain_check').next_run_time})."
    )
    yield
    scheduler.shutdown(wait=False)


# ============================================================
# APP
# ============================================================

app = FastAPI(
    title="MANUSIGHT ML Service",
    version="1.0.0",
    lifespan=lifespan,
)


# ============================================================
# RF1: INITIAL ASSESSMENT
# (Unchanged — RF1 is intentionally excluded from the registry-backed
# reload path; see src/model_cache.py's RELOADABLE_MODELS comment.)
# ============================================================

RF1_MODEL_PATH = Path("models/rf1_initial_assessment.pkl")
RF1_ENCODER_PATH = Path("models/rf1_subject_encoder.pkl")

MODEL_VERSION = "rf1_v2"
AVG_EIC_DURATION_FALLBACK = 3.737


rf1_model = None
rf1_encoder = None

if RF1_MODEL_PATH.exists() and RF1_ENCODER_PATH.exists():
    rf1_model = joblib.load(RF1_MODEL_PATH)
    rf1_encoder = joblib.load(RF1_ENCODER_PATH)

@app.get("/")
def root():
    return {
        "service": "MANUSIGHT ML Service",
        "status": "online",
        "docs_url": "/docs"
    }


class PredictRequest(BaseModel):
    subject_area: str
    eic_workload: int = Field(ge=0)
    avg_eic_duration: Optional[float] = Field(default=None, ge=0)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "rf1_loaded": rf1_model is not None,
        "rf2_early_loaded": LOADED_MODELS.get("rf2_early") is not None,
        "rf2_recalc_loaded": LOADED_MODELS.get("rf2_recalc") is not None,
        "rf3_early_loaded": LOADED_MODELS.get("rf3_early") is not None,
        "rf3_recalc_loaded": LOADED_MODELS.get("rf3_recalc") is not None,
        "rf4_early_loaded": LOADED_MODELS.get("rf4_early") is not None,
        "rf4_recalc_loaded": LOADED_MODELS.get("rf4_recalc") is not None,
        "rf5_early_loaded": LOADED_MODELS.get("rf5_early") is not None,
        "rf5_recalc_loaded": LOADED_MODELS.get("rf5_recalc") is not None,
    }


@app.post("/predict")
def predict(request: PredictRequest):

    if rf1_model is None or rf1_encoder is None:
        raise HTTPException(status_code=503, detail="RF1 model files are not available.")

    avg_duration = (
        request.avg_eic_duration
        if request.avg_eic_duration is not None
        else AVG_EIC_DURATION_FALLBACK
    )

    subject_encoded = rf1_encoder.transform(
        [[request.subject_area]]
    )

    input_data = np.hstack([
        subject_encoded,
        np.array([
            [
                request.eic_workload,
                avg_duration
            ]
        ])
    ])

    prediction = rf1_model.predict(input_data)[0]

    return {
        "predicted_duration_days": round(float(prediction), 2),
        "model_version": MODEL_VERSION
    }


# ============================================================
# RF4: PRODUCTION (EARLY & RECALCULATION)
# ============================================================

class RF4EarlyRequest(BaseModel):
    subject_area: str
    page_count: int = Field(ge=1)


@app.post("/predict-production-early")
def predict_production_early(request: RF4EarlyRequest):
    model = LOADED_MODELS.get("rf4_early")
    if model is None:
        raise HTTPException(status_code=503, detail="RF4 early model is not available.")

    input_data = pd.DataFrame([{
        "subject_area": request.subject_area,
        "page_count": request.page_count
    }])

    prediction = model.predict(input_data)[0]

    return {
        "predicted_duration_days": round(float(prediction), 2),
        "model_version": LOADED_VERSIONS.get("rf4_early", "unknown")
    }


class RF4RecalcRequest(BaseModel):
    subject_area: str
    page_count: int = Field(ge=1)
    twg_copyeditor_workload: int = Field(ge=0)
    twg_typesetter_workload: int = Field(ge=0)
    avg_copyediting_duration: float = Field(ge=0)
    avg_typesetter_duration: float = Field(ge=0)


@app.post("/predict-production-recalc")
def predict_production_recalculation(request: RF4RecalcRequest):
    model = LOADED_MODELS.get("rf4_recalc")
    if model is None:
        raise HTTPException(status_code=503, detail="RF4 recalculation model is not available.")

    input_data = pd.DataFrame([{
        "subject_area": request.subject_area,
        "page_count": request.page_count,
        "twg_copyeditor_workload": request.twg_copyeditor_workload,
        "twg_typesetter_workload": request.twg_typesetter_workload,
        "avg_copyediting_duration": request.avg_copyediting_duration,
        "avg_typesetter_duration": request.avg_typesetter_duration
    }])

    prediction = model.predict(input_data)[0]

    return {
        "predicted_duration_days": round(float(prediction), 2),
        "model_version": LOADED_VERSIONS.get("rf4_recalc", "unknown")
    }


# ============================================================
# RF2: PEER REVIEW EARLY
# ============================================================

class RF2EarlyRequest(BaseModel):
    subject_area: str
    page_count: int = Field(ge=1)


@app.post("/predict-peer-review-early")
def predict_peer_review_early(
    request: RF2EarlyRequest
):
    model = LOADED_MODELS.get("rf2_early")
    if model is None:
        raise HTTPException(status_code=503, detail="RF2 early model is not available.")

    input_data = pd.DataFrame([
        {
            "subject_area": request.subject_area,
            "page_count": request.page_count
        }
    ])

    prediction = model.predict(
        input_data
    )[0]

    return {
        "predicted_duration_days": round(
            float(prediction),
            2
        ),
        "model_version": LOADED_VERSIONS.get("rf2_early", "unknown")
    }


# ============================================================
# RF2: PEER REVIEW RECALCULATION
# ============================================================

class RF2RecalculationRequest(BaseModel):
    subject_area: str
    page_count: int = Field(ge=1)
    reviewer_count: int = Field(ge=0)
    reviewer_workload: float = Field(ge=0)
    reviewer_avg_duration: float = Field(ge=0)
    reviewer_response_rate: float = Field(
        ge=0,
        le=1
    )
    reviewer_subject_match_ratio: float = Field(
        ge=0,
        le=1
    )


@app.post("/predict-peer-review-recalc")
def predict_peer_review_recalculation(
    request: RF2RecalculationRequest
):
    model = LOADED_MODELS.get("rf2_recalc")
    if model is None:
        raise HTTPException(status_code=503, detail="RF2 recalculation model is not available.")

    input_data = pd.DataFrame([
        {
            "subject_area": request.subject_area,
            "page_count": request.page_count,
            "reviewer_count": request.reviewer_count,
            "reviewer_workload": request.reviewer_workload,
            "reviewer_avg_duration": request.reviewer_avg_duration,
            "reviewer_response_rate":
                request.reviewer_response_rate,
            "reviewer_subject_match_ratio":
                request.reviewer_subject_match_ratio
        }
    ])

    prediction = model.predict(
        input_data
    )[0]

    return {
        "predicted_duration_days": round(
            float(prediction),
            2
        ),
        "model_version": LOADED_VERSIONS.get("rf2_recalc", "unknown")
    }


# ============================================================
# RF3: REVISION EARLY
# ============================================================

class RF3EarlyRequest(BaseModel):
    subject_area: str
    page_count: int = Field(ge=1)


@app.post("/predict-revision-early")
def predict_revision_early(
    request: RF3EarlyRequest
):
    model = LOADED_MODELS.get("rf3_early")
    if model is None:
        raise HTTPException(status_code=503, detail="RF3 early model is not available.")

    input_data = pd.DataFrame([
        {
            "subject_area": request.subject_area,
            "page_count": request.page_count
        }
    ])

    prediction = model.predict(
        input_data
    )[0]

    return {
        "predicted_duration_days": round(
            float(prediction),
            2
        ),
        "model_version": LOADED_VERSIONS.get("rf3_early", "unknown")
    }


# ============================================================
# RF3: REVISION RECALCULATION
# ============================================================

class RF3RecalcRequest(BaseModel):
    subject_area: str
    page_count: int = Field(ge=1)
    revision_type: str
    peer_review_duration_days: float = Field(ge=0)
    reviewer_count: int = Field(ge=0)


@app.post("/predict-revision-recalc")
def predict_revision_recalc(
    request: RF3RecalcRequest
):
    model = LOADED_MODELS.get("rf3_recalc")
    if model is None:
        raise HTTPException(status_code=503, detail="RF3 recalculation model is not available.")

    input_data = pd.DataFrame([
        {
            "subject_area": request.subject_area,
            "page_count": request.page_count,
            "revision_type": request.revision_type,
            "peer_review_duration_days":
                request.peer_review_duration_days,
            "reviewer_count": request.reviewer_count
        }
    ])

    prediction = model.predict(
        input_data
    )[0]

    return {
        "predicted_duration_days": round(
            float(prediction),
            2
        ),
        "model_version": LOADED_VERSIONS.get("rf3_recalc", "unknown")
    }


# ============================================================
# RF5: PUBLICATION (EARLY & RECALCULATION)
# ============================================================

class RF5EarlyRequest(BaseModel):
    subject_area: str
    page_count: int = Field(ge=1)


@app.post("/predict-publication-early")
def predict_publication_early(request: RF5EarlyRequest):
    model = LOADED_MODELS.get("rf5_early")
    if model is None:
        raise HTTPException(status_code=503, detail="RF5 early model is not available.")

    input_data = pd.DataFrame([{
        "subject_area": request.subject_area,
        "page_count": request.page_count
    }])

    prediction = model.predict(input_data)[0]

    return {
        "predicted_duration_days": round(float(prediction), 2),
        "model_version": LOADED_VERSIONS.get("rf5_early", "unknown")
    }


class RF5RecalcRequest(BaseModel):
    subject_area: str
    page_count: int = Field(ge=1)
    issue_volume_backlog: int = Field(ge=0)
    editorial_indexing_staff_workload: int = Field(ge=0)


@app.post("/predict-publication-recalc")
def predict_publication_recalculation(request: RF5RecalcRequest):
    model = LOADED_MODELS.get("rf5_recalc")
    if model is None:
        raise HTTPException(status_code=503, detail="RF5 recalculation model is not available.")

    input_data = pd.DataFrame([{
        "subject_area": request.subject_area,
        "page_count": request.page_count,
        "issue_volume_backlog": request.issue_volume_backlog,
        "editorial_indexing_staff_workload": request.editorial_indexing_staff_workload
    }])

    prediction = model.predict(input_data)[0]

    return {
        "predicted_duration_days": round(float(prediction), 2),
        "model_version": LOADED_VERSIONS.get("rf5_recalc", "unknown")
    }

# ============================================================
# MODEL REGISTRY ENDPOINTS (Step A10)
# ============================================================


@app.get("/models/status")
def models_status():
    """Polled by Laravel's MlPredictionService (Step B5) to decide, per
    model, whether to call this service or fall back to the historical
    baseline. Backed entirely by the registry -- reflects whatever is
    currently marked ACTIVE, whether or not it has been hot-reloaded yet."""
    report = registry.status_report()
    # Registry-only status is not enough: a row can be ACTIVE and meet the
    # record floor while its file failed to load (e.g. bad path). Report
    # NOT_READY then, so Laravel falls back to the historical baseline
    # instead of calling an endpoint that cannot answer.
    for name, entry in report.items():
        if name not in RELOADABLE_MODELS:
            continue
        loaded = LOADED_MODELS.get(name) is not None
        entry["loaded"] = loaded
        if not loaded and entry["status"] == "READY":
            entry["status"] = "NOT_READY"
    return report


@app.post("/models/train/{model_name}")
def models_train(model_name: str, _: None = Depends(verify_admin_token)):
    """On-demand retrain-check for one model (admin-token protected) -- for
    manual runs and the capstone demo, distinct from the weekly scheduled
    job. Pulls fresh real data from Laravel's export endpoint, then runs
    the same train_and_validate() path the scheduler uses, so results are
    directly comparable."""
    if model_name not in ALL_MODELS:
        raise HTTPException(status_code=404, detail=f"Unknown model '{model_name}'. Valid: {ALL_MODELS}")

    try:
        real_df = fetch_real_data(model_name)
        result = train_and_validate(model_name, real_df)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}")

    if result.get("action") == "activated":
        reload_active_models()

    return result


@app.post("/models/reload")
def models_reload(_: None = Depends(verify_admin_token)):
    """Manually re-syncs in-memory models from the registry's current ACTIVE
    rows, without training anything. Useful right after a manual DB edit to
    the registry, or to confirm reload works before trusting the scheduler
    to do it automatically post-retrain."""
    return reload_active_models()