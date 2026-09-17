import os
import numpy as np
import pandas as pd


# ============================================================
# Configuration
# ============================================================

OUTPUT_PATH = "data/synthetic/rf3_revision_early_synthetic.csv"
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


# ============================================================
# Main Dataset Generation
# ============================================================

def generate_dataset(n_rows=N_ROWS, random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)

    subject_area = rng.choice(
        SUBJECT_AREAS,
        size=n_rows
    )

    # Typical manuscript page counts
    page_count = rng.integers(
        low=5,
        high=81,
        size=n_rows
    )

    # Subject-based baseline revision durations.
    # These represent historical tendencies in the
    # synthetic publishing workflow.
    subject_base = {
        "Accountancy": 10.5,
        "Social Sciences": 9.0,
        "Business and Management": 10.0,
        "Science and Technology": 11.5,
        "Engineering": 12.0,
        "Mathematics": 9.5,
        "Humanities": 8.5,
        "Home Economics": 8.0,
        "ICT": 10.5,
        "Industrial Arts": 9.5,
    }

    base_duration = np.array(
        [subject_base[s] for s in subject_area]
    )

    # Larger manuscripts generally require more revision time.
    page_effect = page_count * 0.10

    # Random variation to make the synthetic data realistic.
    noise = rng.normal(
        loc=0,
        scale=2.5,
        size=n_rows
    )

    revision_duration = (
        base_duration
        + page_effect
        + noise
    )

    # Keep durations realistic and positive.
    revision_duration = np.clip(
        revision_duration,
        2.0,
        40.0
    )

    revision_duration = np.round(
        revision_duration,
        2
    )

    df = pd.DataFrame({
        "subject_area": subject_area,
        "page_count": page_count,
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

    print("RF-3 Early Dataset")
    print("------------------")
    print(f"Rows: {len(df)}")
    print(f"Output: {OUTPUT_PATH}")
    print()
    print(df.head())


if __name__ == "__main__":
    main()