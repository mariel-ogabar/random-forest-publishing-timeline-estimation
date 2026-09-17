from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field


# ============================================================
# APP
# ============================================================

app = FastAPI(
    title="MANUSIGHT ML Service",
    version="1.0.0"
)


# ============================================================
# RF1: INITIAL ASSESSMENT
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
        "rf2_early_loaded": rf2_early_model is not None,
        "rf2_recalc_loaded": rf2_recalc_model is not None,
        "rf3_early_loaded": rf3_early_model is not None,
        "rf3_recalc_loaded": rf3_recalc_model is not None,
        "rf4_early_loaded": rf4_early_model is not None,
        "rf4_recalc_loaded": rf4_recalc_model is not None,
        "rf5_early_loaded": rf5_early_model is not None,
        "rf5_recalc_loaded": rf5_recalc_model is not None,
    }


@app.post("/predict")
def predict(request: PredictRequest):

    if rf1_model is None or rf1_encoder is None:
        return {
            "status": "error",
            "message": "RF1 model files are not available."
        }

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

RF4_EARLY_MODEL_PATH = Path("models/rf4_production_early.joblib")
RF4_RECALC_MODEL_PATH = Path("models/rf4_production_recalculation.joblib")

RF4_EARLY_VERSION = "rf4_early_v1"
RF4_RECALC_VERSION = "rf4_recalc_v1"

rf4_early_model = None
rf4_recalc_model = None

if RF4_EARLY_MODEL_PATH.exists():
    rf4_early_model = joblib.load(RF4_EARLY_MODEL_PATH)

if RF4_RECALC_MODEL_PATH.exists():
    rf4_recalc_model = joblib.load(RF4_RECALC_MODEL_PATH)


class RF4EarlyRequest(BaseModel):
    subject_area: str
    page_count: int = Field(ge=1)


@app.post("/predict-production-early")
def predict_production_early(request: RF4EarlyRequest):
    if rf4_early_model is None:
        return {
            "status": "error",
            "message": "RF4 early model is not available."
        }

    input_data = pd.DataFrame([{
        "subject_area": request.subject_area,
        "page_count": request.page_count
    }])

    prediction = rf4_early_model.predict(input_data)[0]

    return {
        "predicted_duration_days": round(float(prediction), 2),
        "model_version": RF4_EARLY_VERSION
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
    if rf4_recalc_model is None:
        return {
            "status": "error",
            "message": "RF4 recalculation model is not available."
        }

    input_data = pd.DataFrame([{
        "subject_area": request.subject_area,
        "page_count": request.page_count,
        "twg_copyeditor_workload": request.twg_copyeditor_workload,
        "twg_typesetter_workload": request.twg_typesetter_workload,
        "avg_copyediting_duration": request.avg_copyediting_duration,
        "avg_typesetter_duration": request.avg_typesetter_duration
    }])

    prediction = rf4_recalc_model.predict(input_data)[0]

    return {
        "predicted_duration_days": round(float(prediction), 2),
        "model_version": RF4_RECALC_VERSION
    }


# ============================================================
# RF2: PEER REVIEW EARLY
# ============================================================

RF2_EARLY_MODEL_PATH = Path(
    "models/rf2_peer_review_early.joblib"
)

RF2_RECALC_MODEL_PATH = Path(
    "models/rf2_peer_review_recalculation.joblib"
)

RF2_EARLY_VERSION = "rf2_early_v1"
RF2_RECALC_VERSION = "rf2_recalc_v1"

rf2_early_model = None
rf2_recalc_model = None


if RF2_EARLY_MODEL_PATH.exists():
    rf2_early_model = joblib.load(
        RF2_EARLY_MODEL_PATH
    )


if RF2_RECALC_MODEL_PATH.exists():
    rf2_recalc_model = joblib.load(
        RF2_RECALC_MODEL_PATH
    )


class RF2EarlyRequest(BaseModel):
    subject_area: str
    page_count: int = Field(ge=1)


@app.post("/predict-peer-review-early")
def predict_peer_review_early(
    request: RF2EarlyRequest
):

    if rf2_early_model is None:
        return {
            "status": "error",
            "message": "RF2 early model is not available."
        }

    input_data = pd.DataFrame([
        {
            "subject_area": request.subject_area,
            "page_count": request.page_count
        }
    ])

    prediction = rf2_early_model.predict(
        input_data
    )[0]

    return {
        "predicted_duration_days": round(
            float(prediction),
            2
        ),
        "model_version": RF2_EARLY_VERSION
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

    if rf2_recalc_model is None:
        return {
            "status": "error",
            "message": "RF2 recalculation model is not available."
        }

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

    prediction = rf2_recalc_model.predict(
        input_data
    )[0]

    return {
        "predicted_duration_days": round(
            float(prediction),
            2
        ),
        "model_version": RF2_RECALC_VERSION
    }


# ============================================================
# RF3: REVISION EARLY
# ============================================================

RF3_EARLY_MODEL_PATH = Path(
    "models/rf3_revision_early.joblib"
)

RF3_RECALC_MODEL_PATH = Path(
    "models/rf3_revision.joblib"
)

RF3_EARLY_VERSION = "rf3_v1_early"
RF3_RECALC_VERSION = "rf3_v1_recalc"

rf3_early_model = None
rf3_recalc_model = None


if RF3_EARLY_MODEL_PATH.exists():
    rf3_early_model = joblib.load(
        RF3_EARLY_MODEL_PATH
    )


if RF3_RECALC_MODEL_PATH.exists():
    rf3_recalc_model = joblib.load(
        RF3_RECALC_MODEL_PATH
    )


class RF3EarlyRequest(BaseModel):
    subject_area: str
    page_count: int = Field(ge=1)


@app.post("/predict-revision-early")
def predict_revision_early(
    request: RF3EarlyRequest
):

    if rf3_early_model is None:
        return {
            "status": "error",
            "message": "RF3 early model is not available."
        }

    input_data = pd.DataFrame([
        {
            "subject_area": request.subject_area,
            "page_count": request.page_count
        }
    ])

    prediction = rf3_early_model.predict(
        input_data
    )[0]

    return {
        "predicted_duration_days": round(
            float(prediction),
            2
        ),
        "model_version": RF3_EARLY_VERSION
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

    if rf3_recalc_model is None:
        return {
            "status": "error",
            "message": "RF3 recalculation model is not available."
        }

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

    prediction = rf3_recalc_model.predict(
        input_data
    )[0]

    return {
        "predicted_duration_days": round(
            float(prediction),
            2
        ),
        "model_version": RF3_RECALC_VERSION
    }


# ============================================================
# RF5: PUBLICATION (EARLY & RECALCULATION)
# ============================================================

RF5_EARLY_MODEL_PATH = Path("models/rf5_publication_early.joblib")
RF5_RECALC_MODEL_PATH = Path("models/rf5_publication_recalculation.joblib")

RF5_EARLY_VERSION = "rf5_early_v1"
RF5_RECALC_VERSION = "rf5_recalc_v1"

rf5_early_model = None
rf5_recalc_model = None

if RF5_EARLY_MODEL_PATH.exists():
    rf5_early_model = joblib.load(RF5_EARLY_MODEL_PATH)

if RF5_RECALC_MODEL_PATH.exists():
    rf5_recalc_model = joblib.load(RF5_RECALC_MODEL_PATH)


class RF5EarlyRequest(BaseModel):
    subject_area: str
    page_count: int = Field(ge=1)


@app.post("/predict-publication-early")
def predict_publication_early(request: RF5EarlyRequest):
    if rf5_early_model is None:
        return {
            "status": "error",
            "message": "RF5 early model is not available."
        }

    input_data = pd.DataFrame([{
        "subject_area": request.subject_area,
        "page_count": request.page_count
    }])

    prediction = rf5_early_model.predict(input_data)[0]

    return {
        "predicted_duration_days": round(float(prediction), 2),
        "model_version": RF5_EARLY_VERSION
    }


class RF5RecalcRequest(BaseModel):
    subject_area: str
    page_count: int = Field(ge=1)
    issue_volume_backlog: int = Field(ge=0)
    editorial_indexing_staff_workload: int = Field(ge=0)


@app.post("/predict-publication-recalc")
def predict_publication_recalculation(request: RF5RecalcRequest):
    if rf5_recalc_model is None:
        return {
            "status": "error",
            "message": "RF5 recalculation model is not available."
        }

    input_data = pd.DataFrame([{
        "subject_area": request.subject_area,
        "page_count": request.page_count,
        "issue_volume_backlog": request.issue_volume_backlog,
        "editorial_indexing_staff_workload": request.editorial_indexing_staff_workload
    }])

    prediction = rf5_recalc_model.predict(input_data)[0]

    return {
        "predicted_duration_days": round(float(prediction), 2),
        "model_version": RF5_RECALC_VERSION
    }