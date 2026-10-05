# src/model_cache.py
"""Shared in-memory cache of currently-loaded ACTIVE models, importable by
both main.py (the FastAPI app) and orchestrator.py (the scheduled retrain
job) without a circular import.

Replaces two things the old per-model globals in main.py got wrong:

1. Models used to load once at *import* time from hardcoded static paths
   (e.g. "models/rf2_peer_review_early.joblib") that have no connection to
   the registry at all. Any process restart silently reverted every model
   to whichever file happened to sit at that static path -- while
   /models/status kept reporting the registry's truth (e.g. "v3"), since
   that's a separate DB read untouched by what's actually loaded in memory.
   reload_active_models() is now also called once at FastAPI startup (see
   main.py's lifespan), so a restart re-syncs from the registry instead of
   falling back to the stale static file.

2. Each /predict-* endpoint used to report a hardcoded version string
   (e.g. RF2_EARLY_VERSION = "rf2_early_v1") that reload_active_models()
   never touched -- so even after a correct reload swapped in v3's model
   object, the response label still said "v1". LOADED_VERSIONS is updated
   in the same step as LOADED_MODELS, so the two can never drift apart.
"""
import joblib
from registry import registry
from config.feature_manifests import ALL_MODELS

# RF1 is intentionally excluded: its registry row points at a single .pkl,
# but serving RF1 requires a *pair* (model + subject encoder) that
# train_and_validate() doesn't produce yet (see config/feature_manifests.py's
# RF1 note and build-order item 9) -- reloading it here would silently swap
# in a model with no matching encoder. Extend this once RF1 has its own
# registry-aware training path. RF1 keeps its original load-at-import
# pattern in main.py for now.
RELOADABLE_MODELS = {
    "rf2_early", "rf2_recalc",
    "rf3_early", "rf3_recalc",
    "rf4_early", "rf4_recalc",
    "rf5_early", "rf5_recalc",
}

LOADED_MODELS: dict = {}
LOADED_VERSIONS: dict = {}


def reload_active_models() -> dict:
    """Loads each reloadable model's current ACTIVE registry file into
    LOADED_MODELS, and its version string into LOADED_VERSIONS, so a
    newly-promoted version -- or a restart that lost the previous in-memory
    state -- picks up the registry's actual active version. Never raises: a
    single model's bad/missing file is reported per-model so it can't block
    the other seven from reloading."""
    results = {}

    for model_name in ALL_MODELS:
        if model_name not in RELOADABLE_MODELS:
            results[model_name] = {"reloaded": False, "reason": "not reload-capable yet (see RF1 note)"}
            continue

        active = registry.get_active(model_name)
        if active is None:
            results[model_name] = {"reloaded": False, "reason": "no ACTIVE version in registry"}
            continue

        try:
            LOADED_MODELS[model_name] = joblib.load(active["file_path"])
            LOADED_VERSIONS[model_name] = active["version"]
        except Exception as e:
            results[model_name] = {"reloaded": False, "reason": f"{type(e).__name__}: {e}"}
            continue

        results[model_name] = {"reloaded": True, "version": active["version"], "file_path": active["file_path"]}

    return results