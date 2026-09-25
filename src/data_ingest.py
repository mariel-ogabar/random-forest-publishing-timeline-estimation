# src/data_ingest.py
import os
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

LARAVEL_BASE_URL = os.environ.get("LARAVEL_BASE_URL", "")
ML_EXPORT_TOKEN = os.environ.get("ML_EXPORT_TOKEN", "")

MODEL_TO_EXPORT_SLUG = {
    "rf1_initial_assessment": "rf1-initial-assessment",
    "rf2_early": "rf2-early", "rf2_recalc": "rf2-recalc",
    "rf3_early": "rf3-early", "rf3_recalc": "rf3-recalc",
    "rf4_early": "rf4-early", "rf4_recalc": "rf4-recalc",
    "rf5_early": "rf5-early", "rf5_recalc": "rf5-recalc",
}


def fetch_real_data(model_name: str) -> pd.DataFrame:
    if not LARAVEL_BASE_URL or not ML_EXPORT_TOKEN:
        raise RuntimeError(
            "LARAVEL_BASE_URL and ML_EXPORT_TOKEN must be set as environment "
            "variables before calling fetch_real_data()."
        )
    slug = MODEL_TO_EXPORT_SLUG[model_name]
    resp = requests.get(
        f"{LARAVEL_BASE_URL}/internal/ml-export/{slug}",
        headers={"X-ML-Export-Token": ML_EXPORT_TOKEN},
        timeout=30,
    )
    resp.raise_for_status()
    rows = resp.json()["data"]
    df = pd.DataFrame(rows)
    df["__source"] = "real"
    return df