"""
Tests for RF4: Production (Early + Recalculation).

Covers:
    - Model artifacts load correctly
    - Valid input is accepted and produces a prediction
    - Predictions are numeric, finite, and non-negative

Replaces the old script that loaded the legacy models/production_model.pkl
and models/production_subject_encoder.pkl (superseded by the separated
rf4_production_early / rf4_production_recalculation pipelines).
"""

import math
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent

RF4_EARLY_MODEL_PATH = ROOT_DIR / "models" / "rf4_production_early.joblib"
RF4_RECALC_MODEL_PATH = ROOT_DIR / "models" / "rf4_production_recalculation.joblib"


# -----------------------------
# Fixtures
# -----------------------------

@pytest.fixture(scope="module")
def rf4_early_model():
    assert RF4_EARLY_MODEL_PATH.exists(), (
        f"RF4 early model artifact not found at {RF4_EARLY_MODEL_PATH}"
    )
    return joblib.load(RF4_EARLY_MODEL_PATH)


@pytest.fixture(scope="module")
def rf4_recalc_model():
    assert RF4_RECALC_MODEL_PATH.exists(), (
        f"RF4 recalculation model artifact not found at {RF4_RECALC_MODEL_PATH}"
    )
    return joblib.load(RF4_RECALC_MODEL_PATH)


# -----------------------------
# RF4 Early
# -----------------------------

def test_rf4_early_model_loads(rf4_early_model):
    assert rf4_early_model is not None


@pytest.mark.parametrize(
    "subject_area,page_count",
    [
        ("Information and Communications Technology", 15),
        ("Mathematics", 24),
        ("Humanities", 120),
        ("Engineering", 5),
    ],
)
def test_rf4_early_prediction_across_inputs(rf4_early_model, subject_area, page_count):
    input_data = pd.DataFrame([
        {
            "subject_area": subject_area,
            "page_count": page_count,
        }
    ])

    prediction = rf4_early_model.predict(input_data)

    assert len(prediction) == 1
    predicted_days = float(prediction[0])
    assert math.isfinite(predicted_days)
    assert predicted_days >= 0


def test_rf4_early_unknown_subject_area_does_not_crash(rf4_early_model):
    # The pipeline's OneHotEncoder is configured with handle_unknown="ignore",
    # so an unseen category should not raise.
    input_data = pd.DataFrame([
        {
            "subject_area": "Unknown Subject",
            "page_count": 40,
        }
    ])

    prediction = rf4_early_model.predict(input_data)
    assert math.isfinite(float(prediction[0]))


# -----------------------------
# RF4 Recalculation
# -----------------------------

def test_rf4_recalc_model_loads(rf4_recalc_model):
    assert rf4_recalc_model is not None


def test_rf4_recalc_valid_prediction(rf4_recalc_model):
    input_data = pd.DataFrame([
        {
            "subject_area": "Information and Communications Technology",
            "page_count": 15,
            "twg_copyeditor_workload": 4,
            "twg_typesetter_workload": 3,
            "avg_copyediting_duration": 4.5,
            "avg_typesetter_duration": 3.8,
        }
    ])

    prediction = rf4_recalc_model.predict(input_data)

    assert len(prediction) == 1
    predicted_days = float(prediction[0])
    assert math.isfinite(predicted_days)
    assert predicted_days >= 0


def test_rf4_recalc_unknown_subject_area_does_not_crash(rf4_recalc_model):
    input_data = pd.DataFrame([
        {
            "subject_area": "Unknown Subject",
            "page_count": 40,
            "twg_copyeditor_workload": 2,
            "twg_typesetter_workload": 2,
            "avg_copyediting_duration": 3.0,
            "avg_typesetter_duration": 3.0,
        }
    ])

    prediction = rf4_recalc_model.predict(input_data)
    assert math.isfinite(float(prediction[0]))