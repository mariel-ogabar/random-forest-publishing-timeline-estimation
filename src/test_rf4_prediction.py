import joblib
import numpy as np
import pandas as pd

MODEL_PATH = "models/production_model.pkl"
ENCODER_PATH = "models/production_subject_encoder.pkl"

model = joblib.load(MODEL_PATH)
encoder = joblib.load(ENCODER_PATH)

new_manuscript = pd.DataFrame([
    {
        "subject_area": "Information and Communications Technology",
        "number_of_pages": 15,
        "twg_copyeditor_workload": 4,
        "twg_typesetter_workload": 3,
        "avg_copyediting_duration": 4.5,
        "avg_typesetter_duration": 3.8
    }
])

subject_encoded = encoder.transform(new_manuscript[["subject_area"]])
numeric = new_manuscript[[
    "number_of_pages",
    "twg_copyeditor_workload",
    "twg_typesetter_workload",
    "avg_copyediting_duration",
    "avg_typesetter_duration"
]].to_numpy()

X_new = np.hstack([subject_encoded, numeric])
prediction = model.predict(X_new)

print("\nProduction Model Prediction Test")
print("--------------------------------")
print(f"Subject Area       : {new_manuscript.iloc[0]['subject_area']}")
print(f"Pages              : {new_manuscript.iloc[0]['number_of_pages']}")
print(f"Copyeditor Workload: {new_manuscript.iloc[0]['twg_copyeditor_workload']}")
print(f"Typesetter Workload: {new_manuscript.iloc[0]['twg_typesetter_workload']}")
print(f"Avg Copyediting Duration  : {new_manuscript.iloc[0]['avg_copyediting_duration']} days")
print(f"Avg Typesetter Duration   : {new_manuscript.iloc[0]['avg_typesetter_duration']} days")
print(f"\nPredicted Production Duration: {prediction[0]:.2f} days")