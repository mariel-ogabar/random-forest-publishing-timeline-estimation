# scripts/bootstrap_registry.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.feature_manifests import feature_list
from registry import registry

EXISTING_FILES = {
    "rf1_initial_assessment": "models/rf1_initial_assessment.pkl",
    "rf2_early": "models/rf2_peer_review_early.joblib",
    "rf2_recalc": "models/rf2_peer_review_recalculation.joblib",
    "rf3_early": "models/rf3_revision_early.joblib",
    "rf3_recalc": "models/rf3_revision.joblib",
    "rf4_early": "models/rf4_production_early.joblib",
    "rf4_recalc": "models/rf4_production_recalculation.joblib",
    "rf5_early": "models/rf5_publication_early.joblib",
    "rf5_recalc": "models/rf5_publication_recalculation.joblib",
}

for name, path in EXISTING_FILES.items():
    if registry.get_active(name):
        print(f"{name}: already has an ACTIVE version, skipping.")
        continue
    if not Path(path).exists():
        print(f"{name}: file {path} not found, skipping.")
        continue
    registry.save_version(
        model_name=name, version="v1", status="ACTIVE", file_path=path,
        feature_list=feature_list(name),
        training_record_count=0,
        real_record_count=0, synthetic_record_count=0,
        mae=None, rmse=None, r2=None,
    )
    print(f"{name}: registered v1 as ACTIVE ({path}).")