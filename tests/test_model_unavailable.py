"""When a model failed to load, the service must say so honestly:
/models/status -> NOT_READY (so Laravel uses the baseline) and the predict
endpoint -> HTTP 503 (not a 200 with an error body)."""
from fastapi.testclient import TestClient

import main
from src.model_cache import LOADED_MODELS


def test_unloaded_model_gives_503_and_not_ready(monkeypatch):
    monkeypatch.setattr(main.registry, "status_report", lambda: {
        "rf2_early": {"status": "READY", "active_version": "v3"},
    })
    monkeypatch.setattr(main, "reload_active_models", lambda: {})
    saved = LOADED_MODELS.pop("rf2_early", None)
    try:
        with TestClient(main.app) as client:
            LOADED_MODELS.pop("rf2_early", None)
            status = client.get("/models/status").json()
            assert status["rf2_early"]["status"] == "NOT_READY"
            assert status["rf2_early"]["loaded"] is False

            r = client.post("/predict-peer-review-early",
                            json={"subject_area": "Computer Science", "page_count": 300})
            assert r.status_code == 503
    finally:
        if saved is not None:
            LOADED_MODELS["rf2_early"] = saved
