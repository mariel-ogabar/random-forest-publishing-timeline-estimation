"""
Tests for RF2: Peer Review (Early + Recalculation).

Covers:
    - Model artifacts load correctly
    - Valid input is accepted and produces a prediction
    - Predictions are numeric, finite, and non-negative
"""

import math
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent

RF2_EARLY_MODEL_PATH = ROOT_DIR / "models" / "rf2_peer_review_early.joblib"
RF2_RECALC_MODEL_PATH = ROOT_DIR / "models" / "rf2_peer_review_recalculation.joblib"


# -----------------------------
# Fixtures
# -----------------------------

@pytest.fixture(scope="module")
def rf2_early_model():
    assert RF2_EARLY_MODEL_PATH.exists(), (
        f"RF2 early model artifact not found at {RF2_EARLY_MODEL_PATH}"
    )
    return joblib.load(RF2_EARLY_MODEL_PATH)


@pytest.fixture(scope="module")
def rf2_recalc_model():
    assert RF2_RECALC_MODEL_PATH.exists(), (
        f"RF2 recalculation model artifact not found at {RF2_RECALC_MODEL_PATH}"
    )
    return joblib.load(RF2_RECALC_MODEL_PATH)


# -----------------------------
# RF2 Early
# -----------------------------

def test_rf2_early_model_loads(rf2_early_model):
    assert rf2_early_model is not None


def test_rf2_early_valid_prediction(rf2_early_model):
    input_data = pd.DataFrame([
        {
            "subject_area": "Engineering",
            "page_count": 30,
        }
    ])

    prediction = rf2_early_model.predict(input_data)

    assert prediction is not None
    assert len(prediction) == 1

    predicted_days = float(prediction[0])

    assert isinstance(predicted_days, float)
    assert math.isfinite(predicted_days)
    assert predicted_days >= 0


@pytest.mark.parametrize(
    "subject_area,page_count",
    [
        ("Mathematics", 24),
        ("Humanities", 120),
        ("Science and Technology", 5),
        ("ICT", 300),
    ],
)
def test_rf2_early_prediction_across_inputs(rf2_early_model, subject_area, page_count):
    input_data = pd.DataFrame([
        {
            "subject_area": subject_area,
            "page_count": page_count,
        }
    ])

    prediction = rf2_early_model.predict(input_data)
    predicted_days = float(prediction[0])

    assert math.isfinite(predicted_days)
    assert predicted_days >= 0


def test_rf2_early_unknown_subject_area_does_not_crash(rf2_early_model):
    # The pipeline's OneHotEncoder is configured with handle_unknown="ignore",
    # so an unseen category should not raise.
    input_data = pd.DataFrame([
        {
            "subject_area": "Unknown Subject",
            "page_count": 40,
        }
    ])

    prediction = rf2_early_model.predict(input_data)
    assert math.isfinite(float(prediction[0]))


# -----------------------------
# RF2 Recalculation
# -----------------------------

def test_rf2_recalc_model_loads(rf2_recalc_model):
    assert rf2_recalc_model is not None


def test_rf2_recalc_valid_prediction(rf2_recalc_model):
    input_data = pd.DataFrame([
        {
            "subject_area": "Engineering",
            "page_count": 30,
            "reviewer_count": 3,
            "reviewer_workload": 4.5,
            "reviewer_avg_duration": 12.0,
            "reviewer_response_rate": 0.85,
            "reviewer_subject_match_ratio": 0.9,
        }
    ])

    prediction = rf2_recalc_model.predict(input_data)

    assert prediction is not None
    assert len(prediction) == 1

    predicted_days = float(prediction[0])

    assert isinstance(predicted_days, float)
    assert math.isfinite(predicted_days)
    assert predicted_days >= 0


@pytest.mark.parametrize(
    "reviewer_count,reviewer_workload,reviewer_avg_duration,"
    "reviewer_response_rate,reviewer_subject_match_ratio",
    [
        (1, 0.0, 2.0, 0.40, 0.0),
        (5, 10.0, 30.0, 1.00, 1.0),
        (2, 5.5, 15.3, 0.72, 0.5),
    ],
)
def test_rf2_recalc_prediction_across_inputs(
    rf2_recalc_model,
    reviewer_count,
    reviewer_workload,
    reviewer_avg_duration,
    reviewer_response_rate,
    reviewer_subject_match_ratio,
):
    input_data = pd.DataFrame([
        {
            "subject_area": "Mathematics",
            "page_count": 50,
            "reviewer_count": reviewer_count,
            "reviewer_workload": reviewer_workload,
            "reviewer_avg_duration": reviewer_avg_duration,
            "reviewer_response_rate": reviewer_response_rate,
            "reviewer_subject_match_ratio": reviewer_subject_match_ratio,
        }
    ])

    prediction = rf2_recalc_model.predict(input_data)
    predicted_days = float(prediction[0])

    assert math.isfinite(predicted_days)
    assert predicted_days >= 0


def test_rf2_recalc_missing_column_raises(rf2_recalc_model):
    # Omitting a required feature should fail rather than silently
    # producing a prediction on incomplete data.
    incomplete_input = pd.DataFrame([
        {
            "subject_area": "Engineering",
            "page_count": 30,
            "reviewer_count": 3,
            # reviewer_workload intentionally omitted
            "reviewer_avg_duration": 12.0,
            "reviewer_response_rate": 0.85,
            "reviewer_subject_match_ratio": 0.9,
        }
    ])

    with pytest.raises(Exception):
        rf2_recalc_model.predict(incomplete_input)