import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# Configuration
# ============================================================

DATA_PATH = "data/synthetic/rf3_revision_synthetic.csv"
MODEL_PATH = "models/rf3_revision.joblib"

FEATURES = [
    "subject_area",
    "page_count",
    "revision_type",
    "peer_review_duration_days",
    "reviewer_count",
]

TARGET = "revision_duration_days"

TEST_SIZE = 0.20
RANDOM_STATE = 42


# ============================================================
# Load Dataset
# ============================================================

df = pd.read_csv(DATA_PATH)

X = df[FEATURES]
y = df[TARGET]


# ============================================================
# Chronological 80/20 Split
# ============================================================

split_index = int(
    len(df) * (1 - TEST_SIZE)
)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]


# ============================================================
# Preprocessing
# ============================================================

categorical_features = [
    "subject_area",
    "revision_type",
]

numerical_features = [
    "page_count",
    "peer_review_duration_days",
    "reviewer_count",
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features,
        ),
        (
            "numerical",
            "passthrough",
            numerical_features,
        ),
    ]
)


# ============================================================
# Random Forest Model
# ============================================================

model = RandomForestRegressor(
    n_estimators=100,
    random_state=RANDOM_STATE,
)


pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor,
        ),
        (
            "model",
            model,
        ),
    ]
)


# ============================================================
# Train
# ============================================================

pipeline.fit(
    X_train,
    y_train
)


# ============================================================
# Evaluate
# ============================================================

predictions = pipeline.predict(
    X_test
)

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = mean_squared_error(
    y_test,
    predictions
) ** 0.5

r2 = r2_score(
    y_test,
    predictions
)


# ============================================================
# Feature Importance
# ============================================================

feature_names = pipeline.named_steps[
    "preprocessor"
].get_feature_names_out()

importances = pipeline.named_steps[
    "model"
].feature_importances_

feature_importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances,
}).sort_values(
    by="importance",
    ascending=False
)


# ============================================================
# Print Evaluation
# ============================================================

print()
print("RF-3 Revision Evaluation")
print("------------------------")
print(f"MAE :  {mae:.3f} days")
print(f"RMSE:  {rmse:.3f} days")
print(f"R²  :  {r2:.3f}")
print()
print("Feature Importance:")
print(
    feature_importance_df.to_string(
        index=False
    )
)


# ============================================================
# Save Model
# ============================================================

model_dir = os.path.dirname(
    MODEL_PATH
)

if model_dir:
    os.makedirs(
        model_dir,
        exist_ok=True
    )

joblib.dump(
    pipeline,
    MODEL_PATH
)

print()
print(f"Model saved to: {MODEL_PATH}")