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
issue_volume_backlogs = np.random.randint(0, 10, size=n_samples)          
staff_workloads = np.random.randint(1, 6, size=n_samples)                

durations = []

for p, backlog, workload in zip(pages, issue_volume_backlogs, staff_workloads):
    base_days = 7.0                                                     
    page_effect = (p - 15) * 0.05
    backlog_effect = backlog * 0.30                                   
    workload_effect = workload * 0.20                                   
    noise = np.random.normal(0, 0.7)
    
    total_days = base_days + page_effect + backlog_effect + workload_effect + noise
    durations.append(max(2.0, round(total_days, 2)))

df = pd.DataFrame({
    "manuscript_id": manuscript_ids,
    "subject_area": chosen_subjects,
    "number_of_pages": pages,
    "issue_volume_backlog": issue_volume_backlogs,
    "editorial_indexing_staff_workload": staff_workloads,
    "publication_duration_days": durations
})

output_filename = "rf5_publication_synthetic.csv"
df.to_csv(output_filename, index=False)
print(f"Success! Generated {output_filename} with {n_samples} rows!")