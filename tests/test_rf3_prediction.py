"""
Tests for RF3: Revision (Early + Recalculation).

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

RF3_EARLY_MODEL_PATH = ROOT_DIR / "models" / "rf3_revision_early.joblib"
RF3_RECALC_MODEL_PATH = ROOT_DIR / "models" / "rf3_revision.joblib"


# -----------------------------
# Fixtures
# -----------------------------

@pytest.fixture(scope="module")
def rf3_early_model():
    assert RF3_EARLY_MODEL_PATH.exists(), (
        f"RF3 early model artifact not found at {RF3_EARLY_MODEL_PATH}"
    )
    return joblib.load(RF3_EARLY_MODEL_PATH)


@pytest.fixture(scope="module")
def rf3_recalc_model():
    assert RF3_RECALC_MODEL_PATH.exists(), (
        f"RF3 recalculation model artifact not found at {RF3_RECALC_MODEL_PATH}"
    )
    return joblib.load(RF3_RECALC_MODEL_PATH)


# -----------------------------
# RF3 Early
# -----------------------------

def test_rf3_early_model_loads(rf3_early_model):
    assert rf3_early_model is not None


def test_rf3_early_valid_prediction(rf3_early_model):
    input_data = pd.DataFrame([
        {
            "subject_area": "Engineering",
            "page_count": 30,
        }
    ])

    prediction = rf3_early_model.predict(input_data)

    assert prediction is not None
    assert len(prediction) == 1

    predicted_days = float(prediction[0])

    assert isinstance(predicted_days, float)
    assert math.isfinite(predicted_days)
    assert predicted_days >= 0


@pytest.mark.parametrize(
    "subject_area,page_count",
    [
        ("Accountancy", 45),
        ("Home Economics", 5),
        ("Humanities", 80),
        ("ICT", 60),
    ],
)
def test_rf3_early_prediction_across_inputs(rf3_early_model, subject_area, page_count):
    input_data = pd.DataFrame([
        {
            "subject_area": subject_area,
            "page_count": page_count,
        }
    ])

    prediction = rf3_early_model.predict(input_data)
    predicted_days = float(prediction[0])

    assert math.isfinite(predicted_days)
    assert predicted_days >= 0


# -----------------------------
# RF3 Recalculation
# -----------------------------

def test_rf3_recalc_model_loads(rf3_recalc_model):
    assert rf3_recalc_model is not None


def test_rf3_recalc_valid_prediction(rf3_recalc_model):
    input_data = pd.DataFrame([
        {
            "subject_area": "Engineering",
            "page_count": 30,
            "revision_type": "minor_revision",
            "peer_review_duration_days": 25.0,
            "reviewer_count": 3,
        }
    ])

    prediction = rf3_recalc_model.predict(input_data)

    assert prediction is not None
    assert len(prediction) == 1

    predicted_days = float(prediction[0])

    assert isinstance(predicted_days, float)
    assert math.isfinite(predicted_days)
    assert predicted_days >= 0


@pytest.mark.parametrize(
    "revision_type,peer_review_duration_days,reviewer_count",
    [
        ("major_revision", 45.0, 5),
        ("minor_revision", 10.0, 1),
        ("major_revision", 60.0, 2),
    ],
)
def test_rf3_recalc_prediction_across_inputs(
    rf3_recalc_model,
    revision_type,
    peer_review_duration_days,
    reviewer_count,
):
    input_data = pd.DataFrame([
        {
            "subject_area": "Accountancy",
            "page_count": 45,
            "revision_type": revision_type,
            "peer_review_duration_days": peer_review_duration_days,
            "reviewer_count": reviewer_count,
        }
    ])

    prediction = rf3_recalc_model.predict(input_data)
    predicted_days = float(prediction[0])

    assert math.isfinite(predicted_days)
    assert predicted_days >= 0


def test_rf3_recalc_missing_column_raises(rf3_recalc_model):
    # Omitting a required feature should fail rather than silently
    # producing a prediction on incomplete data.
    incomplete_input = pd.DataFrame([
        {
            "subject_area": "Engineering",
            "page_count": 30,
            "revision_type": "minor_revision",
            # peer_review_duration_days intentionally omitted
            "reviewer_count": 3,
        }
    ])

    with pytest.raises(Exception):
        rf3_recalc_model.predict(incomplete_input)