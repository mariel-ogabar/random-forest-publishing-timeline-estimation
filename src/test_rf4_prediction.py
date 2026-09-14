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
        "twg_typesetter_workload": 3
    }
])

subject_encoded = encoder.transform(new_manuscript[["subject_area"]])
numeric = new_manuscript[[
    "number_of_pages",
    "twg_copyeditor_workload",
    "twg_typesetter_workload"
]].to_numpy()

X_new = np.hstack([subject_encoded, numeric])
prediction = model.predict(X_new)

print("\nProduction Model Prediction Test")
print("--------------------------------")
print(f"Subject Area       : {new_manuscript.iloc[0]['subject_area']}")
print(f"Pages              : {new_manuscript.iloc[0]['number_of_pages']}")
print(f"Copyeditor Workload: {new_manuscript.iloc[0]['twg_copyeditor_workload']}")
print(f"Typesetter Workload: {new_manuscript.iloc[0]['twg_typesetter_workload']}")
print(f"\nPredicted Production Duration: {prediction[0]:.2f} days")