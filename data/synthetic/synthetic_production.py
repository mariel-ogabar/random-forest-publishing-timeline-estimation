import pandas as pd
import numpy as np

np.random.seed(42)
n_samples = 200

subject_areas = [
    "Accountancy",
    "Social Sciences",
    "Business and Management",
    "Science and Technology",
    "Engineering Mathematics",
    "Humanities",
    "Home Economics",
    "Information and Communications Technology",
    "Industrial Arts"
]

manuscript_ids = [f"M-{i:04d}" for i in range(1, n_samples + 1)]
chosen_subjects = np.random.choice(subject_areas, size=n_samples)
pages = np.random.randint(5, 26, size=n_samples)
copyeditor_workloads = np.random.randint(0, 5, size=n_samples)
typesetter_workloads = np.random.randint(0, 5, size=n_samples)
avg_copyediting_durations = np.round(np.random.uniform(2.0, 10.0, size=n_samples), 2)
avg_typesetter_durations = np.round(np.random.uniform(2.0, 10.0, size=n_samples), 2)

durations = []

for p, ce_w, ts_w, avg_ce_d, avg_ts_d in zip(pages, copyeditor_workloads, typesetter_workloads, avg_copyediting_durations, avg_typesetter_durations):
    base_days = 7.0
    page_effect = (p - 15) * 0.08
    workload_effect = (ce_w + ts_w) * 0.15
    history_effect = (avg_ce_d + avg_ts_d) * 0.20
    noise = np.random.normal(0, 0.8)
    total_days = base_days + page_effect + workload_effect + history_effect + noise
    durations.append(max(2.5, round(total_days, 2)))

df = pd.DataFrame({
    "manuscript_id": manuscript_ids,
    "subject_area": chosen_subjects,
    "number_of_pages": pages,
    "twg_copyeditor_workload": copyeditor_workloads,
    "twg_typesetter_workload": typesetter_workloads,
    "avg_copyediting_duration": avg_copyediting_durations,
    "avg_typesetter_duration": avg_typesetter_durations,
    "production_duration_days": durations
})

output_filename = "rf4_production_synthetic.csv"
df.to_csv(output_filename, index=False)
print(f"Success! Generated {output_filename}!")