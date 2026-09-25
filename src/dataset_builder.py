# src/dataset_builder.py
import pandas as pd
from pathlib import Path
from config.feature_manifests import required_columns

SYNTHETIC_PATHS = {
    "rf1_initial_assessment": "data/synthetic/rf1_initial_assessment_synthetic.csv",
    "rf2_early": "data/synthetic/rf2_peer_review_early_synthetic.csv",
    "rf2_recalc": "data/synthetic/rf2_peer_review_recalculation_synthetic.csv",
    "rf3_early": "data/synthetic/rf3_revision_early_synthetic.csv",
    "rf3_recalc": "data/synthetic/rf3_revision_synthetic.csv",
    "rf4_early": "data/synthetic/rf4_production_synthetic.csv",
    "rf4_recalc": "data/synthetic/rf4_production_synthetic.csv",
    "rf5_early": "data/synthetic/rf5_publication_synthetic.csv",
    "rf5_recalc": "data/synthetic/rf5_publication_synthetic.csv",
}


def load_synthetic(model_name: str) -> pd.DataFrame:
    path = Path(SYNTHETIC_PATHS[model_name])
    if not path.exists():
        return pd.DataFrame(columns=required_columns(model_name))
    df = pd.read_csv(path)
    df["__source"] = "synthetic"
    return df


def build_dataset(model_name: str, real_df: pd.DataFrame, min_real_for_real_only: int) -> pd.DataFrame:
    """
    Real-data-first:
    - If real_df already has >= min_real_for_real_only valid rows, use ONLY real data.
    - Otherwise, top up with synthetic data (clearly tagged via __source) so the
      pipeline is still runnable, but this dataset alone cannot mark a model
      READY for production (see eligibility.py's is_ready_for_production).
    """
    cols = required_columns(model_name)

    real_df = real_df.copy()
    if "__source" not in real_df.columns:
        real_df["__source"] = "real"  # defensive default: callers that forget to
        # tag their DataFrame (e.g. ad-hoc tests) still get treated as real data,
        # since this function has no way to know otherwise.

    missing = [c for c in cols if c not in real_df.columns]
    if missing:
        raise ValueError(f"{model_name}: real export missing columns {missing}")
    real_df = real_df.dropna(subset=cols)

    if len(real_df) >= min_real_for_real_only:
        return real_df[cols + ["__source"]].reset_index(drop=True)

    synth_df = load_synthetic(model_name)
    if len(synth_df):
        synth_df = synth_df.dropna(subset=cols)
    combined = pd.concat(
        [real_df[cols + ["__source"]], synth_df[cols + ["__source"]] if len(synth_df) else synth_df],
        ignore_index=True,
    )
    return combined


def chronological_split(df: pd.DataFrame, test_size: float = 0.2):
    split = int(len(df) * (1 - test_size))
    return df.iloc[:split], df.iloc[split:]


def record_counts(df: pd.DataFrame) -> dict:
    return {
        "total": len(df),
        "real": int((df["__source"] == "real").sum()),
        "synthetic": int((df["__source"] == "synthetic").sum()),
    }