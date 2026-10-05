# config/feature_manifests.py
"""
Single source of truth for every model's prediction point, target,
and allowed features. dataset_builder.py and main.py both import this
file instead of hardcoding column lists — that is what prevents an
early model from ever being trained on a recalculation-only feature.

NOTE on RF4/RF5 legacy scripts: train_rf4.py and train_rf5.py used
"number_of_pages" and produced production_model.pkl / publication_model.pkl,
but main.py never loads those two files — only the *_early / *_recalculation
joblib pipelines are wired to the API. Those two legacy scripts/files are
superseded and are NOT part of this manifest. Delete or archive them (see
Step A4 cleanup note) to avoid confusion.
"""

MANIFESTS = {
    "rf1_initial_assessment": {
        "categorical": ["subject_area"],
        "numeric": ["eic_workload", "avg_eic_duration"],
        "target": "initial_assessment_duration_days",
        "prediction_point": "submission",
        "stage": "initial_assessment",
        "model_file_prefix": "rf1_initial_assessment",
    },
    "rf2_early": {
        "categorical": ["subject_area"],
        "numeric": ["page_count"],
        "target": "peer_review_duration_days",
        "prediction_point": "submission",
        "stage": "peer_review",
        "model_file_prefix": "rf2_early",
    },
    "rf2_recalc": {
        "categorical": ["subject_area"],
        "numeric": [
            "page_count", "reviewer_count", "reviewer_workload",
            "reviewer_avg_duration", "reviewer_response_rate",
            "reviewer_subject_match_ratio",
        ],
        "target": "peer_review_duration_days",
        "prediction_point": "reviewer_assignment",
        "stage": "peer_review",
        "model_file_prefix": "rf2_recalc",
    },
    "rf3_early": {
        "categorical": ["subject_area"],
        "numeric": ["page_count"],
        "target": "revision_duration_days",
        "prediction_point": "submission",
        "stage": "revision",
        "model_file_prefix": "rf3_early",
    },
    "rf3_recalc": {
        "categorical": ["subject_area", "revision_type"],
        "numeric": ["page_count", "peer_review_duration_days", "reviewer_count"],
        "target": "revision_duration_days",
        "prediction_point": "final_decision",
        "stage": "revision",
        "model_file_prefix": "rf3_recalc",
    },
    "rf4_early": {
        "categorical": ["subject_area"],
        "numeric": ["page_count"],
        "target": "production_duration_days",
        "prediction_point": "submission",
        "stage": "production",
        "model_file_prefix": "rf4_early",
    },
    "rf4_recalc": {
        "categorical": ["subject_area"],
        "numeric": [
            "page_count", "twg_copyeditor_workload", "twg_typesetter_workload",
            "avg_copyediting_duration", "avg_typesetter_duration",
        ],
        "target": "production_duration_days",
        "prediction_point": "twg_assignment",
        "stage": "production",
        "model_file_prefix": "rf4_recalc",
    },
    "rf5_early": {
        "categorical": ["subject_area"],
        "numeric": ["page_count"],
        "target": "publication_duration_days",
        "prediction_point": "submission",
        "stage": "publication",
        "model_file_prefix": "rf5_early",
    },
    "rf5_recalc": {
        "categorical": ["subject_area"],
        "numeric": ["page_count", "issue_volume_backlog", "editorial_indexing_staff_workload"],
        "target": "publication_duration_days",
        "prediction_point": "publication_active",
        "stage": "publication",
        "model_file_prefix": "rf5_recalc",
    },
}

EARLY_MODELS = ["rf2_early", "rf3_early", "rf4_early", "rf5_early"]
RECALC_MODELS = ["rf2_recalc", "rf3_recalc", "rf4_recalc", "rf5_recalc"]
ALL_MODELS = list(MANIFESTS.keys())


def feature_list(model_name: str) -> list[str]:
    m = MANIFESTS[model_name]
    return m["categorical"] + m["numeric"]


def required_columns(model_name: str) -> list[str]:
    return feature_list(model_name) + [MANIFESTS[model_name]["target"]]