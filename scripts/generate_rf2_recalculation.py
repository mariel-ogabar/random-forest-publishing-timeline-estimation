import os
import numpy as np
import pandas as pd

rng=np.random.default_rng(42)
N=1500

subjects=[
    "Accountancy",
    "Social Sciences",
    "Business and Management",
    "Science and Technology",
    "Engineering",
    "Mathematics",
    "Humanities",
    "Home Economics",
    "ICT",
    "Industrial Arts"
]

subject_effects={
    "Accountancy":0,
    "Social Sciences":0,
    "Business and Management":0,
    "Science and Technology":2,
    "Engineering":2,
    "Mathematics":2,
    "Humanities":-2,
    "Home Economics":0,
    "ICT":0,
    "Industrial Arts":0
}

subject_probs=[0.10,0.10,0.10,0.10,0.10,0.10,0.10,0.10,0.10,0.10]

page_count=rng.integers(5,301,size=N)
subject_area=rng.choice(subjects,size=N,p=subject_probs)

reviewer_counts=[1,2,3,4,5]
reviewer_count=rng.choice(
    reviewer_counts,
    size=N,
    p=[0.10,0.40,0.35,0.10,0.05]
)

reviewer_workload=[]
reviewer_avg_duration=[]
reviewer_response_rate=[]
reviewer_subject_match_ratio=[]

for i in range(N):
    count=reviewer_count[i]

    workload=rng.choice(
        [rng.integers(0,3),rng.integers(3,6),rng.integers(6,9),rng.integers(9,11)],
        size=count,
        p=[0.30,0.40,0.20,0.10]
    )

    avg_duration=rng.choice(
        [rng.integers(2,8),rng.integers(8,15),rng.integers(15,22),rng.integers(22,31)],
        size=count,
        p=[0.15,0.35,0.30,0.20]
    )

    response_rate=rng.choice(
        [
            rng.uniform(0.40,0.59),
            rng.uniform(0.60,0.79),
            rng.uniform(0.80,0.89),
            rng.uniform(0.90,1.00)
        ],
        size=count,
        p=[0.15,0.30,0.30,0.25]
    )

    matches=rng.random(count)<0.70

    reviewer_workload.append(np.mean(workload))
    reviewer_avg_duration.append(np.mean(avg_duration))
    reviewer_response_rate.append(np.mean(response_rate))
    reviewer_subject_match_ratio.append(np.mean(matches))

reviewer_workload=np.array(reviewer_workload)
reviewer_avg_duration=np.array(reviewer_avg_duration)
reviewer_response_rate=np.array(reviewer_response_rate)
reviewer_subject_match_ratio=np.array(reviewer_subject_match_ratio)

page_effect=((page_count-5)/295)*6
reviewer_count_effect=((reviewer_count-1)/4)*4
workload_effect=(reviewer_workload/10)*6
avg_duration_effect=((reviewer_avg_duration-2)/28)*8
response_rate_effect=((reviewer_response_rate-0.40)/0.60)*(-4)
subject_match_effect=reviewer_subject_match_ratio*(-3)

subject_area_effect=np.array([
    subject_effects[s] for s in subject_area
])

random_variation=rng.uniform(-8,8,size=N)

peer_review_duration_days=(
    30
    +page_effect
    +reviewer_count_effect
    +workload_effect
    +avg_duration_effect
    +response_rate_effect
    +subject_match_effect
    +subject_area_effect
    +random_variation
)

peer_review_duration_days=np.clip(
    np.round(peer_review_duration_days),
    5,
    60
).astype(int)

df=pd.DataFrame({
    "subject_area":subject_area,
    "page_count":page_count,
    "reviewer_count":reviewer_count,
    "reviewer_workload":np.round(reviewer_workload,2),
    "reviewer_avg_duration":np.round(reviewer_avg_duration,2),
    "reviewer_response_rate":np.round(reviewer_response_rate,2),
    "reviewer_subject_match_ratio":np.round(reviewer_subject_match_ratio,2),
    "peer_review_duration_days":peer_review_duration_days
})

output_path="data/synthetic/rf2_peer_review_recalculation_synthetic.csv"

os.makedirs(os.path.dirname(output_path),exist_ok=True)

df.to_csv(output_path,index=False)

print("Dataset generated successfully!")
print("Rows:",len(df))
print("Columns:",len(df.columns))
print("Missing values:",df.isnull().sum().sum())
print("Duplicates:",df.duplicated().sum())
print("\nReviewer count distribution:")
print(df["reviewer_count"].value_counts().sort_index())
print("\nRanges:")
print("Page count:",df["page_count"].min(),"-",df["page_count"].max())
print("Reviewer count:",df["reviewer_count"].min(),"-",df["reviewer_count"].max())
print("Reviewer workload:",df["reviewer_workload"].min(),"-",df["reviewer_workload"].max())
print("Reviewer average duration:",df["reviewer_avg_duration"].min(),"-",df["reviewer_avg_duration"].max())
print("Response rate:",df["reviewer_response_rate"].min(),"-",df["reviewer_response_rate"].max())
print("Subject match ratio:",df["reviewer_subject_match_ratio"].min(),"-",df["reviewer_subject_match_ratio"].max())
print("Peer review duration:",df["peer_review_duration_days"].min(),"-",df["peer_review_duration_days"].max())

print("\nFirst 5 rows:")
print(df.head())

print("\nSaved to:")
print(output_path)