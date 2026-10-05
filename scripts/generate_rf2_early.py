import os

import numpy as np
import pandas as pd

from pathlib import Path

# ============================================================
# Configuration
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PATH = ROOT_DIR / "data" / "synthetic" / "rf2_peer_review_early_synthetic.csv"

N_ROWS = 1500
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
    "ICT",
    "Industrial Arts",
]

# Consistent with generate_rf2_recalculation.py: STEM-leaning subjects
# tend to take slightly longer to review; Humanities slightly less.
SUBJECT_EFFECTS = {
    "Accountancy": 0,
    "Social Sciences": 0,
    "Business and Management": 0,
    "Science and Technology": 2,
    "Engineering": 2,
    "Mathematics": 2,
    "Humanities": -2,
    "Home Economics": 0,
    "ICT": 0,
    "Industrial Arts": 0,
}

SUBJECT_PROBS = [0.10] * 10


# ============================================================
# Main Dataset Generation
# ============================================================

def generate_dataset(n_rows=N_ROWS, random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)

    subject_area = rng.choice(SUBJECT_AREAS, size=n_rows, p=SUBJECT_PROBS)

    # Typical manuscript page counts.
    page_count = rng.integers(low=5, high=301, size=n_rows)

    # Larger manuscripts take a little longer to review, and each
    # subject area has its own baseline tendency; a bounded random
    # component keeps the data realistic without leaking any
    # reviewer-level information.
    page_effect = ((page_count - 5) / 295) * 6

    subject_area_effect = np.array(
        [SUBJECT_EFFECTS[s] for s in subject_area]
    )

    random_variation = rng.uniform(-8, 8, size=n_rows)

    peer_review_duration_days = (
        30
        + page_effect
        + subject_area_effect
        + random_variation
    )

    peer_review_duration_days = np.clip(
        np.round(peer_review_duration_days),
        5,
        60,
    ).astype(int)

    df = pd.DataFrame({
        "subject_area": subject_area,
        "page_count": page_count,
        "peer_review_duration_days": peer_review_duration_days,
    })

    return df


# ============================================================
# Save Dataset
# ============================================================

def main():
    df = generate_dataset()

    os.makedirs(OUTPUT_PATH.parent, exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print("RF-2 Early Dataset")
    print("------------------")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print()
    print("Page count range:", df["page_count"].min(), "-", df["page_count"].max())
    print(
        "Peer review duration range:",
        df["peer_review_duration_days"].min(),
        "-",
        df["peer_review_duration_days"].max(),
    )
    print()
    print("First 5 rows:")
    print(df.head())
    print()
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()