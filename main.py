import numpy as np
import pandas as pd
import joblib

from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Optional

# -----------------------------
# 1. Load model + encoder once at startup
# -----------------------------
# Matches the artifacts produced by src/train_rf1.py. Both are retrained
# on 3 features only (subject_area, eic_workload, avg_eic_duration) —
# completeness_flag was dropped since Laravel has no way to compute it
# yet. If these are ever retrained on a different feature set, bump
# MlPrediction::RF1_MODEL_VERSION on the Laravel side to match.

MODEL_PATH = "models/rf1_initial_assessment.pkl"
ENCODER_PATH = "models/rf1_subject_encoder.pkl"

model = joblib.load(MODEL_PATH)
encoder = joblib.load(ENCODER_PATH)

MODEL_VERSION = "rf1_v2"

# Training-set mean of avg_eic_duration (rf1_initial_assessment_synthetic.csv,
# 1000 rows, no nulls). Used only as a fallback when Laravel sends null —
# which happens for an EIC with no closed initial_assessment manuscripts
# yet (MlPrediction::avg_eic_duration is a whereNotNull()->avg(), which
# returns null with zero matching rows). RandomForestRegressor can't
# accept NaN directly, so a null has to become *some* number; using the
# training mean is a neutral placeholder rather than 0, which would look
# like an unrealistically fast EIC and skew the prediction low.
AVG_EIC_DURATION_FALLBACK = 3.737

app = FastAPI(title="MANUSIGHT ML Service")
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


class PredictResponse(BaseModel):
    predicted_days: float
    model_version: str
    used_avg_eic_duration_fallback: bool


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    avg_eic_duration = payload.avg_eic_duration
    used_fallback = avg_eic_duration is None

    if used_fallback:
        avg_eic_duration = AVG_EIC_DURATION_FALLBACK

    # Same shape as training: encoder was fit on a DataFrame with a
    # named "subject_area" column, so transform() needs one too (a plain
    # list works but triggers a sklearn feature-names mismatch warning).
    # Unknown subject areas are handled via handle_unknown="ignore"
    # (encoded as all-zeros) rather than raising.
    subject_df = pd.DataFrame([{"subject_area": payload.subject_area}])
    subject_encoded = encoder.transform(subject_df)

    numeric = np.array([[payload.eic_workload, avg_eic_duration]])

    features = np.hstack([subject_encoded, numeric])

    predicted_days = float(model.predict(features)[0])

    return PredictResponse(
        predicted_days=round(predicted_days, 2),
        model_version=MODEL_VERSION,
        used_avg_eic_duration_fallback=used_fallback,
    )

# -----------------------------
# Production Model Artifacts & Version
# -----------------------------
PROD_MODEL_PATH = "models/production_model.pkl"
PROD_ENCODER_PATH = "models/production_subject_encoder.pkl"

prod_model = joblib.load(PROD_MODEL_PATH)
prod_encoder = joblib.load(PROD_ENCODER_PATH)

PROD_MODEL_VERSION = "rf4_v1"

class ProductionPredictRequest(BaseModel):
    subject_area: str
    number_of_pages: int = Field(ge=1)
    twg_copyeditor_workload: int = Field(ge=0)
    twg_typesetter_workload: int = Field(ge=0)
    avg_copyediting_duration: float = Field(ge=0)
    avg_typesetter_duration: float = Field(ge=0)

class ProductionPredictResponse(BaseModel):
    predicted_days: float
    model_version: str

@app.post("/predict/production", response_model=ProductionPredictResponse)
def predict_production(payload: ProductionPredictRequest):
    subject_df = pd.DataFrame([{"subject_area": payload.subject_area}])
    subject_encoded = prod_encoder.transform(subject_df)

    numeric = np.array([[
        payload.number_of_pages,
        payload.twg_copyeditor_workload,
        payload.twg_typesetter_workload,
        payload.avg_copyediting_duration,
        payload.avg_typesetter_duration
    ]])

    features = np.hstack([subject_encoded, numeric])
    predicted_days = float(prod_model.predict(features)[0])

    return ProductionPredictResponse(
        predicted_days=round(predicted_days, 2),
        model_version=PROD_MODEL_VERSION,
    )

# -----------------------------
# RF-2 Peer Review — Early & Recalculation Model Artifacts & Versions
# -----------------------------
# Unlike RF-1/RF-4, these are saved as full sklearn Pipelines (the
# ColumnTransformer/OneHotEncoder is baked in), so no separate encoder
# file is loaded and no manual encoding is needed at predict time —
# just build a DataFrame with the same column names used in training
# (see src/train_rf2_early.py / src/train_rf2_recalculation.py) and
# call pipeline.predict() directly.

RF2_EARLY_MODEL_PATH = "models/rf2_peer_review_early.joblib"
RF2_RECALC_MODEL_PATH = "models/rf2_peer_review_recalculation.joblib"

rf2_early_pipeline = joblib.load(RF2_EARLY_MODEL_PATH)
rf2_recalc_pipeline = joblib.load(RF2_RECALC_MODEL_PATH)

RF2_EARLY_MODEL_VERSION = "rf2_early_v1"
RF2_RECALC_MODEL_VERSION = "rf2_recalc_v1"


class PeerReviewEarlyRequest(BaseModel):
    subject_area: str
    page_count: int = Field(ge=1)


class PeerReviewEarlyResponse(BaseModel):
    predicted_days: float
    model_version: str


@app.post("/predict-peer-review-early", response_model=PeerReviewEarlyResponse)
def predict_peer_review_early(payload: PeerReviewEarlyRequest):
    # Same shape as training: a DataFrame with the exact column names
    # the ColumnTransformer was fit on (subject_area, page_count).
    X = pd.DataFrame([{
        "subject_area": payload.subject_area,
        "page_count": payload.page_count,
    }])

    predicted_days = float(rf2_early_pipeline.predict(X)[0])

    return PeerReviewEarlyResponse(
        predicted_days=round(predicted_days, 2),
        model_version=RF2_EARLY_MODEL_VERSION,
    )


class PeerReviewRecalcRequest(BaseModel):
    subject_area: str
    page_count: int = Field(ge=1)
    reviewer_count: int = Field(ge=0)
    reviewer_workload: float = Field(ge=0)
    reviewer_avg_duration: float = Field(ge=0)
    reviewer_response_rate: float = Field(ge=0)
    reviewer_subject_match_ratio: float = Field(ge=0)


class PeerReviewRecalcResponse(BaseModel):
    predicted_days: float
    model_version: str


@app.post("/predict-peer-review-recalc", response_model=PeerReviewRecalcResponse)
def predict_peer_review_recalc(payload: PeerReviewRecalcRequest):
    # Column order doesn't matter here — the pipeline's ColumnTransformer
    # selects by name — but every column the training script listed in
    # CATEGORICAL_FEATURES + NUMERIC_FEATURES must be present.
    X = pd.DataFrame([{
        "subject_area": payload.subject_area,
        "page_count": payload.page_count,
        "reviewer_count": payload.reviewer_count,
        "reviewer_workload": payload.reviewer_workload,
        "reviewer_avg_duration": payload.reviewer_avg_duration,
        "reviewer_response_rate": payload.reviewer_response_rate,
        "reviewer_subject_match_ratio": payload.reviewer_subject_match_ratio,
    }])

    predicted_days = float(rf2_recalc_pipeline.predict(X)[0])

    return PeerReviewRecalcResponse(
        predicted_days=round(predicted_days, 2),
        model_version=RF2_RECALC_MODEL_VERSION,
    )


# -----------------------------
# Publication Model Artifacts & Version
# -----------------------------
import os
from fastapi import HTTPException

PUB_MODEL_PATH = "models/publication_model.pkl"
PUB_ENCODER_PATH = "models/publication_subject_encoder.pkl"

# Safe loading
if os.path.exists(PUB_MODEL_PATH) and os.path.exists(PUB_ENCODER_PATH):
    pub_model = joblib.load(PUB_MODEL_PATH)
    pub_encoder = joblib.load(PUB_ENCODER_PATH)
else:
    pub_model = None
    pub_encoder = None

PUB_MODEL_VERSION = "rf5_v1"

class PublicationPredictRequest(BaseModel):
    subject_area: str
    number_of_pages: int = Field(ge=1)
    issue_volume_backlog: int = Field(ge=0)
    editorial_indexing_staff_workload: int = Field(ge=0)

class PublicationPredictResponse(BaseModel):
    predicted_days: float
    model_version: str

@app.post("/predict/publication", response_model=PublicationPredictResponse)
def predict_publication(payload: PublicationPredictRequest):
    if pub_model is None or pub_encoder is None:
        raise HTTPException(
            status_code=503, 
            detail="Publication model artifacts are not yet deployed or available."
        )

    subject_df = pd.DataFrame([{"subject_area": payload.subject_area}])
    subject_encoded = pub_encoder.transform(subject_df)

    numeric = np.array([[
        payload.number_of_pages,
        payload.issue_volume_backlog,
        payload.editorial_indexing_staff_workload
    ]])

    features = np.hstack([subject_encoded, numeric])
    predicted_days = float(pub_model.predict(features)[0])

    return PublicationPredictResponse(
        predicted_days=round(predicted_days, 2),
        model_version=PUB_MODEL_VERSION,
    )
