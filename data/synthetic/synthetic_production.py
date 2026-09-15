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

durations = []
for p, ce_w, ts_w in zip(pages, copyeditor_workloads, typesetter_workloads):
    base_days = 7.0
    page_effect = (p - 15) * 0.08
    workload_effect = (ce_w + ts_w) * 0.15
    noise = np.random.normal(0, 0.8)
    total_days = base_days + page_effect + workload_effect + noise
    durations.append(max(2.5, round(total_days, 2)))

df = pd.DataFrame({
    "manuscript_id": manuscript_ids,
    "subject_area": chosen_subjects,
    "number_of_pages": pages,
    "twg_copyeditor_workload": copyeditor_workloads,
    "twg_typesetter_workload": typesetter_workloads,
    "production_duration_days": durations
})

output_filename = "rf4_production_synthetic.csv"
df.to_csv(output_filename, index=False)
print(f"Matagumpay na na-generate ang {output_filename}!")