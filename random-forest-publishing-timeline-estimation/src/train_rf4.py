import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -----------------------------
# 1. Load dataset
# -----------------------------

DATA_PATH = "data/synthetic/rf4_production_synthetic.csv"

df = pd.read_csv(DATA_PATH)

# -----------------------------
# 2. Define features and target
# -----------------------------

FEATURES = [
    "subject_area",
    "number_of_pages",
    "twg_copyeditor_workload",
    "twg_typesetter_workload",
    "avg_copyediting_duration",
    "avg_typesetter_duration"
]

TARGET = "production_duration_days"

X = df[FEATURES]
y = df[TARGET]

# -----------------------------
# 3. Chronological split
# -----------------------------

split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# -----------------------------
# 4. One-hot encode subject area
# -----------------------------

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

X_train_subject = encoder.fit_transform(
    X_train[["subject_area"]]
)

X_test_subject = encoder.transform(
    X_test[["subject_area"]]
)

# -----------------------------
# 5. Add numerical features
# -----------------------------

numeric_features = [
    "number_of_pages",
    "twg_copyeditor_workload",
    "twg_typesetter_workload",
    "avg_copyediting_duration",
    "avg_typesetter_duration"
]

X_train_numeric = X_train[numeric_features].to_numpy()
X_test_numeric = X_test[numeric_features].to_numpy()

X_train_processed = np.hstack([
    X_train_subject,
    X_train_numeric
])

X_test_processed = np.hstack([
    X_test_subject,
    X_test_numeric
])

# -----------------------------
# 6. Train Production Model
# -----------------------------

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(
    X_train_processed,
    y_train
)

# -----------------------------
# 7. Predict
# -----------------------------

y_pred = model.predict(X_test_processed)

# -----------------------------
# 8. Evaluate
# -----------------------------

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nProduction Model Evaluation")
print("---------------------------")
print(f"MAE :  {mae:.3f} days")
print(f"RMSE:  {rmse:.3f} days")
print(f"R²  :  {r2:.3f}")

# -----------------------------
# 9. Feature importance
# -----------------------------

encoded_subject_names = encoder.get_feature_names_out(
    ["subject_area"]
)

feature_names = list(encoded_subject_names) + numeric_features

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": model.feature_importances_
}).sort_values(
    "importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance_df.to_string(index=False))

# -----------------------------
# 10. Save model and encoder
# -----------------------------

joblib.dump(
    model,
    "models/production_model.pkl"
)

joblib.dump(
    encoder,
    "models/production_subject_encoder.pkl"
)

print("\nProduction model and encoder saved.")