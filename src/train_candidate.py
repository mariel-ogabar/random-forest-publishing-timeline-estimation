# src/train_candidate.py
import numpy as np
from pathlib import Path
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config.feature_manifests import MANIFESTS, feature_list
from src.dataset_builder import build_dataset, chronological_split, record_counts
from src.eligibility import should_retrain, is_ready_for_production, policy_for
from registry import registry


def _fit_pipeline(X_train, y_train, categorical, numeric):
    preprocessor = ColumnTransformer(transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numeric", "passthrough", numeric),
    ])
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=100, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)
    return pipeline


def _evaluate(pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    return {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2": float(r2_score(y_test, y_pred)),
    }


def _passes(candidate_metrics, active_metrics, policy):
    metric = policy["acceptance"]["metric"]
    max_regression = policy["acceptance"]["max_regression_pct"]
    if active_metrics is None:
        return candidate_metrics["r2"] > 0 and candidate_metrics[metric] >= 0
    # A model that predicts worse than the mean (R2 <= 0) is never acceptable,
    # even if its MAE happens to beat a weak incumbent.
    if candidate_metrics["r2"] <= 0:
        return False
    allowed = active_metrics[metric] * (1 + max_regression / 100)
    return candidate_metrics[metric] <= allowed


def train_and_validate(model_name: str, real_df) -> dict:
    """
    Returns a result dict describing what happened — never raises on a
    "just not eligible" or "candidate failed" outcome, only on real errors
    (missing columns, I/O failure), so the orchestrator can log-and-continue
    across all 9 models independently.
    """
    manifest = MANIFESTS[model_name]
    policy = policy_for(model_name)

    required = [manifest["target"]] + feature_list(model_name)
    real_valid = real_df.dropna(subset=required) if len(real_df) else real_df
    real_count = len(real_valid)

    eligible, reason = should_retrain(model_name, real_count)
    if not eligible:
        return {"model": model_name, "action": "skipped", "reason": reason}

    dataset = build_dataset(model_name, real_valid, policy["min_new_real_records"])
    counts = record_counts(dataset)

    train_df, test_df = chronological_split(dataset)
    if len(test_df) < policy["acceptance"]["min_test_rows"]:
        return {"model": model_name, "action": "skipped",
                "reason": f"test split only {len(test_df)} rows, need {policy['acceptance']['min_test_rows']}"}

    X_train, y_train = train_df[feature_list(model_name)], train_df[manifest["target"]]
    X_test, y_test = test_df[feature_list(model_name)], test_df[manifest["target"]]

    candidate = _fit_pipeline(X_train, y_train, manifest["categorical"], manifest["numeric"])
    candidate_metrics = _evaluate(candidate, X_test, y_test)

    active_row = registry.get_active(model_name)
    active_metrics = None
    if active_row:
        try:
            active_model = joblib.load(active_row["file_path"])
            active_metrics = _evaluate(active_model, X_test, y_test)
        except Exception as e:
            # Bootstrap-registered legacy models (e.g. RF1's separate encoder
            # file) may not load as a single Pipeline the same way candidates
            # do. Treat "can't fairly compare" as "no baseline to beat" rather
            # than crashing the whole retrain attempt.
            active_metrics = None

    passes = _passes(candidate_metrics, active_metrics, policy)
    version = registry.next_version(model_name)

    out_dir = Path("models") / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    # as_posix(): str(Path) yields backslashes on Windows, which then fail to
    # load on Linux when the registry DB is deployed to Azure.
    file_path = (out_dir / f"{model_name}_{version}.joblib").as_posix()
    joblib.dump(candidate, file_path)

    registry.save_version(
        model_name=model_name, version=version,
        status="ACTIVE" if passes else "CANDIDATE",
        file_path=file_path, feature_list=feature_list(model_name),
        training_record_count=len(train_df), real_record_count=counts["real"],
        synthetic_record_count=counts["synthetic"],
        mae=candidate_metrics["mae"], rmse=candidate_metrics["rmse"], r2=candidate_metrics["r2"],
        compared_against=active_row["version"] if active_row else None,
    )

    if passes:
        if active_row:
            registry.retire(model_name, active_row["version"])
        registry.activate(model_name, version)
        action = "activated"
    else:
        registry.reject(model_name, version)
        action = "rejected"

    return {
        "model": model_name, "action": action, "version": version,
        "candidate_metrics": candidate_metrics, "active_metrics": active_metrics,
        "record_counts": counts,
        "ready_for_production": is_ready_for_production(model_name, counts["real"]),
    }