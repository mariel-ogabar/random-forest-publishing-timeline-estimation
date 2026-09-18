import joblib
import numpy as np
import pandas as pd

MODEL_PATH = "models/publication_model.pkl"
ENCODER_PATH = "models/publication_subject_encoder.pkl"

model = joblib.load(MODEL_PATH)
encoder = joblib.load(ENCODER_PATH)

# Dummy test data para sa Publication Stage (RF-5)
new_manuscript = pd.DataFrame([
    {
        "subject_area": "Social Sciences",
        "number_of_pages": 18,
        "issue_volume_backlog": 3,
        "editorial_indexing_staff_workload": 2
    }
])

subject_encoded = encoder.transform(new_manuscript[["subject_area"]])
numeric = new_manuscript[[
    "number_of_pages",
    "issue_volume_backlog",
    "editorial_indexing_staff_workload"
]].to_numpy()

X_new = np.hstack([subject_encoded, numeric])
prediction = model.predict(X_new)

print("\nPublication Model Prediction Test")
print("---------------------------------")
print(f"Subject Area       : {new_manuscript.iloc[0]['subject_area']}")
print(f"Pages              : {new_manuscript.iloc[0]['number_of_pages']}")
print(f"Issue Backlog      : {new_manuscript.iloc[0]['issue_volume_backlog']}")
print(f"Staff Workload     : {new_manuscript.iloc[0]['editorial_indexing_staff_workload']}")
print(f"\nPredicted Publication Duration: {prediction[0]:.2f} days")