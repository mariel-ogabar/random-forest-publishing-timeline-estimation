
import os

import numpy as np
import pandas as pd

from pathlib import Path

# ============================================================
# Configuration
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PATH = ROOT_DIR / "data" / "synthetic" / "rf1_initial_assessment_synthetic.csv"

N_ROWS = 1000
N_EICS = 10
RANDOM_STATE = 42


# ============================================================
# Subject Areas
# ============================================================

SUBJECT_AREAS = [
    "Accountancy",
    "Social Sciences",
    "Business and Management",
    "Science and Technology",
    "Engineering",
    "Mathematics",
    "Humanities",
    "Home Economics",
    "Information and Communications Technology",
    "Industrial Arts",
]


# ============================================================
# Main Dataset Generation
# ============================================================

def generate_dataset(n_rows=N_ROWS, n_eics=N_EICS, random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)

    # -----------------------------------------------------
    # 1. Editors-in-Chief pool.
    # Each EIC has their own current workload (open manuscripts
    # assigned to them) and a historical average assessment
    # duration. Both are known at submission time.
    # -----------------------------------------------------

    eic_ids = [f"EIC-{i:03d}" for i in range(1, n_eics + 1)]

    eic_base_workload = rng.integers(0, 21, size=n_eics)
    eic_base_avg_duration = np.round(rng.uniform(3.0, 6.5, size=n_eics), 1)

    manuscript_ids = [f"M-{i:04d}" for i in range(1, n_rows + 1)]

    assigned_eic_idx = rng.integers(0, n_eics, size=n_rows)
    eic_id = np.array(eic_ids)[assigned_eic_idx]

    # Small day-to-day fluctuation around each EIC's baseline
    # workload/duration, so values are not perfectly constant
    # per EIC (as in the current dataset).
    eic_workload = np.clip(
        eic_base_workload[assigned_eic_idx]
        + rng.integers(-2, 3, size=n_rows),
        0,
        20,
    )

    avg_eic_duration = np.round(
        np.clip(
            eic_base_avg_duration[assigned_eic_idx]
            + rng.normal(0, 0.3, size=n_rows),
            2.5,
            7.0,
        ),
        1,
    )

    # -----------------------------------------------------
    # 2. Subject area and completeness of submission.
    # -----------------------------------------------------

    subject_area = rng.choice(SUBJECT_AREAS, size=n_rows)

    # Most submissions pass the completeness checklist
    # (all required files/forms present) on first submission.
    completeness_flag = rng.choice(
        [0, 1],
        size=n_rows,
        p=[0.20, 0.80],
    )

    # -----------------------------------------------------
    # 3. Initial assessment duration.
    # Higher EIC workload and lower historical speed (higher
    # avg_eic_duration) both push duration up. An incomplete
    # submission (completeness_flag == 0) costs extra time
    # because the EIC must first request missing materials.
    # -----------------------------------------------------

    workload_effect = eic_workload * 0.06
    duration_effect = (avg_eic_duration - 3.0) * 0.35
    incompleteness_effect = np.where(completeness_flag == 0, 0.8, 0.0)

    noise = rng.normal(0, 0.5, size=n_rows)

    initial_assessment_duration_days = (
        2.6
        + workload_effect
        + duration_effect
        + incompleteness_effect
        + noise
    )

    initial_assessment_duration_days = np.clip(
        initial_assessment_duration_days,
        0.5,
        7.0,
    )

    initial_assessment_duration_days = np.round(
        initial_assessment_duration_days,
        3,
    )

    df = pd.DataFrame({
        "manuscript_id": manuscript_ids,
        "eic_id": eic_id,
        "subject_area": subject_area,
        "eic_workload": eic_workload,
        "avg_eic_duration": avg_eic_duration,
        "completeness_flag": completeness_flag,
        "initial_assessment_duration_days": initial_assessment_duration_days,
    })

    return df


# ============================================================
# Save Dataset
# ============================================================

def main():
    df = generate_dataset()

    os.makedirs(OUTPUT_PATH.parent, exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print("RF-1 Initial Assessment Dataset")
    print("--------------------------------")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print()
    print("EIC workload range:", df["eic_workload"].min(), "-", df["eic_workload"].max())
    print("Avg EIC duration range:", df["avg_eic_duration"].min(), "-", df["avg_eic_duration"].max())
    print("Completeness flag distribution:")
    print(df["completeness_flag"].value_counts())
    print(
        "Initial assessment duration range:",
        df["initial_assessment_duration_days"].min(),
        "-",
        df["initial_assessment_duration_days"].max(),
    )
    print()
    print("First 5 rows:")
    print(df.head())
    print()
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()