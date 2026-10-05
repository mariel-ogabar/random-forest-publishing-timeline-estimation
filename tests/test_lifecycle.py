"""
Lifecycle tests: acceptance rule, retrain eligibility, and registry state
transitions. Run from the repo root:  pytest tests/test_lifecycle.py -v

The registry is redirected to a temporary SQLite file per test, so these
tests never touch registry/model_registry.db or any real model.
"""
import pytest

from registry import registry
from src.eligibility import should_retrain, is_ready_for_production, policy_for
from src.train_candidate import _passes


@pytest.fixture(autouse=True)
def temp_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "DB_PATH", tmp_path / "test_registry.db")


def _save(name, version, status="CANDIDATE", real=50, mae=4.0):
    registry.save_version(
        name, version, status, f"models/{name}_{version}.joblib",
        ["f1", "f2"], real, real, 0, mae, mae * 1.3, 0.5,
    )


POLICY_STRICT = {"acceptance": {"metric": "mae", "max_regression_pct": 0}}
POLICY_TOLERANT = {"acceptance": {"metric": "mae", "max_regression_pct": 10}}


# ---- _passes(): candidate vs active acceptance rule ----------------------

def test_first_model_passes_if_r2_positive():
    assert _passes({"mae": 5.0, "rmse": 6.0, "r2": 0.3}, None, POLICY_STRICT)


def test_first_model_fails_if_r2_not_positive():
    assert not _passes({"mae": 5.0, "rmse": 6.0, "r2": -0.1}, None, POLICY_STRICT)


def test_better_candidate_replaces_active():
    assert _passes({"mae": 3.5, "r2": 0.6}, {"mae": 4.2}, POLICY_STRICT)


def test_equal_mae_passes_under_zero_regression():
    assert _passes({"mae": 4.2, "r2": 0.6}, {"mae": 4.2}, POLICY_STRICT)


def test_worse_candidate_rejected_under_strict_policy():
    assert not _passes({"mae": 4.3, "r2": 0.6}, {"mae": 4.2}, POLICY_STRICT)


def test_tolerance_allows_small_regression():
    assert _passes({"mae": 4.5, "r2": 0.6}, {"mae": 4.2}, POLICY_TOLERANT)
    assert not _passes({"mae": 4.7, "r2": 0.6}, {"mae": 4.2}, POLICY_TOLERANT)


# ---- should_retrain(): per-model eligibility -----------------------------

def test_no_active_below_floor_not_eligible():
    floor = policy_for("rf2_early")["min_new_real_records"]
    ok, _ = should_retrain("rf2_early", floor - 1)
    assert not ok


def test_no_active_at_floor_eligible():
    floor = policy_for("rf2_early")["min_new_real_records"]
    ok, _ = should_retrain("rf2_early", floor)
    assert ok


def test_active_needs_growth_not_just_floor():
    _save("rf2_early", "v1", "ACTIVE", real=100)
    ok, reason = should_retrain("rf2_early", 105)  # 5% < min_pct_increase (10)
    assert not ok and "growth" in reason


def test_active_with_enough_growth_eligible():
    _save("rf2_early", "v1", "ACTIVE", real=100)
    ok, _ = should_retrain("rf2_early", 120)
    assert ok


def test_models_are_independent():
    _save("rf2_early", "v1", "ACTIVE", real=100)
    # rf4_early has no active model and too few records; rf2_early growth is unaffected
    assert not should_retrain("rf4_early", 5)[0]
    assert should_retrain("rf2_early", 120)[0]


# ---- readiness ------------------------------------------------------------

def test_readiness_uses_model_floor():
    floor = policy_for("rf3_recalc")["min_new_real_records"]
    assert not is_ready_for_production("rf3_recalc", floor - 1)
    assert is_ready_for_production("rf3_recalc", floor)


def test_status_report_all_not_ready_on_fresh_deploy():
    report = registry.status_report()
    assert len(report) == 9
    assert all(v["status"] == "NOT_READY" for v in report.values())


def test_status_report_ready_only_with_enough_real_records():
    floor = policy_for("rf2_early")["min_new_real_records"]
    _save("rf2_early", "v1", "ACTIVE", real=floor)
    _save("rf3_early", "v1", "ACTIVE", real=1)  # active but too little real data
    report = registry.status_report()
    assert report["rf2_early"]["status"] == "READY"
    assert report["rf3_early"]["status"] == "NOT_READY"


# ---- registry transitions: activation, retirement, rejection -------------

def test_next_version_increments():
    assert registry.next_version("rf2_early") == "v1"
    _save("rf2_early", "v1")
    assert registry.next_version("rf2_early") == "v2"


def test_accepted_candidate_retires_old_active():
    _save("rf2_early", "v1", "ACTIVE")
    _save("rf2_early", "v2", "CANDIDATE")
    registry.retire("rf2_early", "v1")
    registry.activate("rf2_early", "v2")
    assert registry.get_active("rf2_early")["version"] == "v2"


def test_rejected_candidate_leaves_active_untouched():
    _save("rf2_early", "v1", "ACTIVE")
    _save("rf2_early", "v2", "CANDIDATE")
    registry.reject("rf2_early", "v2")
    assert registry.get_active("rf2_early")["version"] == "v1"


def test_history_is_preserved():
    _save("rf2_early", "v1", "ACTIVE")
    _save("rf2_early", "v2", "CANDIDATE")
    registry.reject("rf2_early", "v2")
    import sqlite3
    with sqlite3.connect(registry.DB_PATH) as c:
        n = c.execute("SELECT COUNT(*) FROM model_versions WHERE model_name='rf2_early'").fetchone()[0]
    assert n == 2  # nothing deleted

# ---- Windows-path normalization + R2 floor -------------------------------

def test_backslash_file_path_is_normalized_on_read_and_write():
    registry.save_version(
        "rf2_early", "v1", "ACTIVE", "models\\rf2_early\\rf2_early_v1.joblib",
        ["f1"], 50, 50, 0, 1.0, 1.2, 0.5,
    )
    assert registry.get_active("rf2_early")["file_path"] == "models/rf2_early/rf2_early_v1.joblib"


def test_legacy_backslash_row_is_repaired_on_read():
    registry.save_version("rf2_early", "v1", "ACTIVE", "models/x.joblib", ["f1"], 50, 50, 0, 1.0, 1.2, 0.5)
    with registry._conn() as c:
        c.execute("UPDATE model_versions SET file_path=?", ("models\\rf2_early\\rf2_early_v3.joblib",))
    assert registry.get_active("rf2_early")["file_path"] == "models/rf2_early/rf2_early_v3.joblib"


def test_candidate_with_nonpositive_r2_rejected_even_if_mae_better():
    active = {"mae": 2.0, "rmse": 3.0, "r2": 0.1}
    cand = {"mae": 0.87, "rmse": 1.5, "r2": -0.405}
    assert not _passes(cand, active, POLICY_STRICT)
