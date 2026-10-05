# src/orchestrator.py
import logging
from config.feature_manifests import ALL_MODELS
from src.data_ingest import fetch_real_data
from src.model_cache import reload_active_models
from src.train_candidate import train_and_validate

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ml_orchestrator")


def run_check_and_retrain_all() -> list[dict]:
    results = []
    for model_name in ALL_MODELS:
        try:
            real_df = fetch_real_data(model_name)
            result = train_and_validate(model_name, real_df)
            if result.get("action") == "activated":
                # Kept here (not just in main.py's scheduled-job wrapper) so
                # this function stays correct if it's ever run standalone --
                # e.g. as a separate GitHub Actions cron process decoupled
                # from the FastAPI app, per the alternative architecture
                # noted during the original build-order discussion.
                reload_active_models()
        except Exception as e:
            logger.warning(f"{model_name}: orchestrator error - {type(e).__name__}: {e}")
            result = {"model": model_name, "action": "error", "reason": str(e)}
        results.append(result)
    logger.info(f"Orchestrator run complete: {len(results)} models processed.")
    return results