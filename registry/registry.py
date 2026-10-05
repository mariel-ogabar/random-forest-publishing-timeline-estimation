# registry/registry.py
import sqlite3
import json
from pathlib import Path
from datetime import datetime, timezone

DB_PATH = Path("registry/model_registry.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS model_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    version TEXT NOT NULL,
    status TEXT NOT NULL,              -- ACTIVE | CANDIDATE | REJECTED | RETIRED
    file_path TEXT NOT NULL,
    feature_list TEXT NOT NULL,        -- json
    training_record_count INTEGER NOT NULL,
    real_record_count INTEGER NOT NULL,
    synthetic_record_count INTEGER NOT NULL,
    mae REAL, rmse REAL, r2 REAL,
    compared_against TEXT,
    trained_at TEXT NOT NULL,
    UNIQUE(model_name, version)
);
CREATE INDEX IF NOT EXISTS idx_model_status ON model_versions(model_name, status);
"""


def _norm_path(file_path):
    """Registry paths must be POSIX-style so a row written on Windows still
    resolves on Linux (Azure App Service). Backslashes become '/'."""
    return file_path.replace("\\", "/") if isinstance(file_path, str) else file_path


def _conn():
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def next_version(model_name: str) -> str:
    with _conn() as c:
        row = c.execute(
            "SELECT version FROM model_versions WHERE model_name=? ORDER BY id DESC LIMIT 1",
            (model_name,),
        ).fetchone()
    if row is None:
        return "v1"
    n = int(row[0].lstrip("v")) + 1
    return f"v{n}"


def get_active(model_name: str) -> dict | None:
    with _conn() as c:
        row = c.execute(
            "SELECT * FROM model_versions WHERE model_name=? AND status='ACTIVE'",
            (model_name,),
        ).fetchone()
        if row is None:
            return None
        cols = [d[0] for d in c.execute("SELECT * FROM model_versions LIMIT 0").description]
    record = dict(zip(cols, row))
    record["file_path"] = _norm_path(record["file_path"])
    return record


def save_version(model_name, version, status, file_path, feature_list,
                  training_record_count, real_record_count, synthetic_record_count,
                  mae, rmse, r2, compared_against=None):
    with _conn() as c:
        c.execute(
            """INSERT INTO model_versions
               (model_name, version, status, file_path, feature_list,
                training_record_count, real_record_count, synthetic_record_count,
                mae, rmse, r2, compared_against, trained_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (model_name, version, status, _norm_path(file_path), json.dumps(feature_list),
             training_record_count, real_record_count, synthetic_record_count,
             mae, rmse, r2, compared_against,
             datetime.now(timezone.utc).isoformat()),
        )


def retire(model_name: str, version: str):
    with _conn() as c:
        c.execute(
            "UPDATE model_versions SET status='RETIRED' WHERE model_name=? AND version=?",
            (model_name, version),
        )


def activate(model_name: str, version: str):
    with _conn() as c:
        c.execute(
            "UPDATE model_versions SET status='ACTIVE' WHERE model_name=? AND version=?",
            (model_name, version),
        )


def reject(model_name: str, version: str):
    with _conn() as c:
        c.execute(
            "UPDATE model_versions SET status='REJECTED' WHERE model_name=? AND version=?",
            (model_name, version),
        )


def status_report() -> dict:
    """Used by GET /models/status. `READY` means the active version was both
    trained AND validated against enough real data to meet its own policy
    floor (see eligibility.is_ready_for_production) — not merely "a file
    exists". Deferred import avoids a circular import with eligibility.py,
    which itself imports `registry` at module load time; safe here since
    status_report() only runs after both modules are fully loaded."""
    from config.feature_manifests import ALL_MODELS
    from src.eligibility import is_ready_for_production
    report = {}
    for name in ALL_MODELS:
        active = get_active(name)
        ready = bool(active) and is_ready_for_production(name, active["real_record_count"])
        report[name] = {
            "status": "READY" if ready else "NOT_READY",
            "active_version": active["version"] if active else None,
            "mae": active["mae"] if active else None,
            "rmse": active["rmse"] if active else None,
            "r2": active["r2"] if active else None,
            "real_record_count": active["real_record_count"] if active else 0,
            "trained_at": active["trained_at"] if active else None,
        }
    return report