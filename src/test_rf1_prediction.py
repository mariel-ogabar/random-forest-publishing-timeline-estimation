import joblib
import numpy as np
import pandas as pd

# -----------------------------
# 1. Load trained model
# -----------------------------

MODEL_PATH = "ml/models/rf1_initial_assessment.pkl"
ENCODER_PATH = "ml/models/rf1_subject_encoder.pkl"

model = joblib.load(MODEL_PATH)
encoder = joblib.load(ENCODER_PATH)

# -----------------------------
# 2. Create a new manuscript
# -----------------------------

new_manuscript = pd.DataFrame([
    {
        "subject_area": "Information and Communications Technology",
        "eic_workload": 10,
        "avg_eic_duration": 4.2
    }
])

# -----------------------------
# 3. One-hot encode subject
# -----------------------------

subject_encoded = encoder.transform(
    new_manuscript[["subject_area"]]
)

# -----------------------------
# 4. Add numerical features
# -----------------------------

numeric_features = [
    "eic_workload",
    "avg_eic_duration"
]

numeric = new_manuscript[
    numeric_features
].to_numpy()

# -----------------------------
# 5. Combine features
# -----------------------------

X_new = np.hstack([
    subject_encoded,
    numeric
])

# -----------------------------
# 6. Predict
# -----------------------------

prediction = model.predict(X_new)

predicted_days = prediction[0]

# -----------------------------
# 7. Display result
# -----------------------------

print("\nRF-1 Prediction Test")
print("--------------------")

print(
    f"Subject Area      : "
    f"{new_manuscript.iloc[0]['subject_area']}"
)

print(
    f"EIC Workload      : "
    f"{new_manuscript.iloc[0]['eic_workload']}"
)

print(
    f"Avg EIC Duration  : "
    f"{new_manuscript.iloc[0]['avg_eic_duration']} days"
)

print(
    f"\nPredicted IA Duration: "
    f"{predicted_days:.2f} days"
)