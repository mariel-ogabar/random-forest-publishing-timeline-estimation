import os
import numpy as np
import pandas as pd


# ============================================================
# Configuration
# ============================================================

OUTPUT_PATH = "data/synthetic/rf3_revision_synthetic.csv"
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


REVISION_TYPES = [
    "minor_revision",
    "major_revision",
]


# ============================================================
# Main Dataset Generation
# ============================================================

def generate_dataset(n_rows=N_ROWS, random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)

    subject_area = rng.choice(
        SUBJECT_AREAS,
        size=n_rows
    )

    page_count = rng.integers(
        low=5,
        high=81,
        size=n_rows
    )

    revision_type = rng.choice(
        REVISION_TYPES,
        size=n_rows,
        p=[0.60, 0.40]
    )

    # Peer review duration in days.
    peer_review_duration_days = np.round(
        rng.uniform(
            low=3.0,
            high=30.0,
            size=n_rows
        ),
        2
    )

    # Number of reviewers assigned to the manuscript.
    reviewer_count = rng.integers(
        low=1,
        high=5,
        size=n_rows
    )

    # --------------------------------------------------------
    # Subject-area baseline
    # --------------------------------------------------------

    subject_base = {
        "Accountancy": 9.5,
        "Social Sciences": 8.5,
        "Business and Management": 9.5,
        "Science and Technology": 10.5,
        "Engineering": 11.0,
        "Mathematics": 9.0,
        "Humanities": 8.0,
        "Home Economics": 7.5,
        "ICT": 9.5,
        "Industrial Arts": 8.5,
    }

    base_duration = np.array(
        [subject_base[s] for s in subject_area]
    )

    # --------------------------------------------------------
    # Page count effect
    # --------------------------------------------------------

    page_effect = page_count * 0.08

    # --------------------------------------------------------
    # Revision type effect
    # --------------------------------------------------------

    revision_type_effect = np.where(
        revision_type == "major_revision",
        6.0,
        0.0
    )

    # --------------------------------------------------------
    # Peer review effect
    #
    # Longer peer review is treated as an indicator of
    # potentially more extensive feedback.
    # --------------------------------------------------------

    peer_review_effect = peer_review_duration_days * 0.12

    # --------------------------------------------------------
    # Reviewer count effect
    # --------------------------------------------------------

    reviewer_effect = reviewer_count * 0.8

    # --------------------------------------------------------
    # Random variation
    # --------------------------------------------------------

    noise = rng.normal(
        loc=0,
        scale=2.0,
        size=n_rows
    )

    revision_duration = (
        base_duration
        + page_effect
        + revision_type_effect
        + peer_review_effect
        + reviewer_effect
        + noise
    )

    # Keep durations realistic.
    revision_duration = np.clip(
        revision_duration,
        2.0,
        60.0
    )

    revision_duration = np.round(
        revision_duration,
        2
    )

    df = pd.DataFrame({
        "subject_area": subject_area,
        "page_count": page_count,
        "revision_type": revision_type,
        "peer_review_duration_days": peer_review_duration_days,
        "reviewer_count": reviewer_count,
        "revision_duration_days": revision_duration,
    })

    return df


# ============================================================
# Save Dataset
# ============================================================

def main():
    df = generate_dataset()

    output_dir = os.path.dirname(OUTPUT_PATH)

    if output_dir:
        os.makedirs(
            output_dir,
            exist_ok=True
        )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("RF-3 Revision Dataset")
    print("---------------------")
    print(f"Rows: {len(df)}")
    print(f"Output: {OUTPUT_PATH}")
    print()
    print(df.head())


if __name__ == "__main__":
    main()