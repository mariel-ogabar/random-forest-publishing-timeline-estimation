import os

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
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
# RF-4 Recalculation predicts Production duration once TWG workloads
# and average durations are assigned, alongside base features.

CATEGORICAL_FEATURES = [
    "subject_area"
]

NUMERIC_FEATURES = [
    "number_of_pages",
    "twg_copyeditor_workload",
    "twg_typesetter_workload",
    "avg_copyediting_duration",
    "avg_typesetter_duration"
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

TARGET = "production_duration_days"

REQUIRED_COLUMNS = FEATURES + [TARGET]

missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]

if missing_columns:
    raise ValueError(
        f"RF-4 Recalculation dataset is missing required column(s): {missing_columns}. "
        f"Found columns: {list(df.columns)}"
    )

# -----------------------------
# 3. Handle missing/invalid rows
# -----------------------------

before_rows = len(df)

df = df.dropna(subset=REQUIRED_COLUMNS)

df = df[
    (df["number_of_pages"] > 0) &
    (df["twg_copyeditor_workload"] >= 0) &
    (df["twg_typesetter_workload"] >= 0) &
    (df["avg_copyediting_duration"] >= 0) &
    (df["avg_typesetter_duration"] >= 0) &
    (df["production_duration_days"] > 0)
]

after_rows = len(df)
dropped_rows = before_rows - after_rows

if dropped_rows > 0:
    print(f"Dropped {dropped_rows} invalid/missing row(s) out of {before_rows}.")

df = df.reset_index(drop=True)

X = df[FEATURES]
y = df[TARGET]

# -----------------------------
# 4. Chronological split (80/20)
# -----------------------------

split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# -----------------------------
# 5. Preprocessing pipeline
# -----------------------------

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ("numeric", "passthrough", NUMERIC_FEATURES)
    ]
)

# -----------------------------
# 6. Build and train RF-4 Recalculation pipeline
# -----------------------------

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

pipeline.fit(X_train, y_train)

# -----------------------------
# 7. Predict
# -----------------------------

y_pred = pipeline.predict(X_test)

# -----------------------------
# 8. Evaluate
# -----------------------------

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nRF-4 Production Recalculation Evaluation")
print("----------------------------------------")
print(f"MAE :  {mae:.3f} days")
print(f"RMSE:  {rmse:.3f} days")
print(f"R²  :  {r2:.3f}")

# -----------------------------
# 9. Feature importance
# -----------------------------

feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
importances = pipeline.named_steps["regressor"].feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values(
    "importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance_df.to_string(index=False))

# -----------------------------
# 10. Save the trained pipeline
# -----------------------------

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "rf4_production_recalculation.joblib")

os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(pipeline, MODEL_PATH)

print(f"\nRF-4 Production Recalculation pipeline saved to {MODEL_PATH}")