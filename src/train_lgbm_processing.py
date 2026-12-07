from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from lightgbm import LGBMRegressor


INPUT_PATH = Path(
    "data/processed/sf_modeling_workload.csv"
)

OUTPUT_PATH = Path(
    "data/processed/lgbm_processing_test_predictions.csv"
)


print("Loading corrected modeling data...")

df = pd.read_csv(
    INPUT_PATH,
    low_memory=False
)

df.columns = [
    column.strip().lower().replace(" ", "_")
    for column in df.columns
]

# Basic conversions
df["permit_number"] = (
    df["permit_number"]
    .astype("string")
    .str.strip()
)

df["days_to_issue"] = pd.to_numeric(
    df["days_to_issue"],
    errors="coerce"
)

df["filed_date"] = pd.to_datetime(
    df["filed_date"],
    format="mixed",
    errors="coerce"
)

df["filed_year"] = df["filed_date"].dt.year
df["filed_month"] = df["filed_date"].dt.month

# Keep valid permits from 2005–2024
df = df[
    df["filed_year"].between(2005, 2024)
    & df["days_to_issue"].notna()
    & (df["days_to_issue"] >= 0)
].copy()

# OTC permits are handled with their historical range.
# This model focuses on complex/non-OTC permits.
df = df[
    df["permit_category"] != "Over-the-counter"
].copy()

print("Non-OTC rows:", len(df))
print("Unique permits:", df["permit_number"].nunique())

# Convert numeric source fields
numeric_source_columns = [
    "estimated_cost",
    "number_of_existing_stories",
    "number_of_proposed_stories",
    "existing_units",
    "proposed_units",
    "plansets",
    "description_word_count",
    "description_missing",
    "has_adu_description",
    "has_structural_work",
    "has_foundation_work",
    "has_addition_work",
    "has_fire_work",
    "has_change_of_use",
    "has_demolition_work",
    "has_electrical_work",
    "has_plumbing_work",
    "has_mechanical_work",
    "has_roofing_work",
]

for column in numeric_source_columns:
    if column in df.columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

# Convert ADU to a numeric binary feature
adu_text = (
    df["adu"]
    .astype("string")
    .str.strip()
    .str.upper()
)

df["adu"] = adu_text.map({
    "TRUE": 1,
    "FALSE": 0,
    "YES": 1,
    "NO": 0,
    "Y": 1,
    "N": 0,
    "1": 1,
    "0": 0,
})

# Create project-size change features
df["story_change"] = (
    df["number_of_proposed_stories"]
    - df["number_of_existing_stories"]
)

df["unit_change"] = (
    df["proposed_units"]
    - df["existing_units"]
)

# Categorical features
categorical_features = [
    "permit_type",
    "permit_type_definition",
    "permit_category",
    "existing_use",
    "proposed_use",
    "application_submission_method",
    "neighborhoods_-_analysis_boundaries",
    "zipcode",
    "supervisor_district",
]

# Add missing-value indicators for categorical fields
for column in categorical_features:
    missing_column = f"{column}_missing"

    df[missing_column] = (
        df[column]
        .isna()
        .astype(int)
    )

    df[column] = (
        df[column]
        .astype("string")
        .fillna("Unknown")
    )

categorical_missing_features = [
    f"{column}_missing"
    for column in categorical_features
]

# Numeric features retained after diagnostic analysis
numeric_features = [
    "filed_year",
    "filed_month",
    "estimated_cost",
    "number_of_proposed_stories",
    "proposed_units",
    "plansets",
    "story_change",
    "unit_change",
    "adu",
    "description_word_count",
    "description_missing",
    "has_adu_description",
    "has_structural_work",
    "has_foundation_work",
    "has_addition_work",
    "has_fire_work",
    "has_change_of_use",
    "has_demolition_work",
    "has_electrical_work",
    "has_plumbing_work",
    "has_mechanical_work",
    "has_roofing_work",
    "prior_3m_category_median",
    "prior_12m_category_median",
    "prior_3m_permit_volume",
    "prior_12m_permit_volume",
] + categorical_missing_features

required_features = (
    categorical_features
    + numeric_features
)

missing_features = [
    column
    for column in required_features
    if column not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing feature columns: {missing_features}"
    )

# Chronological split
train = df[
    df["filed_year"] <= 2019
].copy()

validation = df[
    df["filed_year"].between(2020, 2021)
].copy()

test = df[
    df["filed_year"].between(2022, 2024)
].copy()

print("\nChronological split:")
print("Training rows:", len(train))
print("Validation rows:", len(validation))
print("Testing rows:", len(test))

X_train = train[required_features]
y_train = train["days_to_issue"]

X_validation = validation[required_features]
y_validation = validation["days_to_issue"]

X_test = test[required_features]
y_test = test["days_to_issue"]

# Category-median baseline
category_medians = (
    train
    .groupby("permit_category")["days_to_issue"]
    .median()
)

overall_median = train["days_to_issue"].median()

validation_baseline = (
    validation["permit_category"]
    .map(category_medians)
    .fillna(overall_median)
)

test_baseline = (
    test["permit_category"]
    .map(category_medians)
    .fillna(overall_median)
)

# Preprocessing
numeric_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy="median",
            add_indicator=True
        )
    )
])

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy="most_frequent"
        )
    ),
    (
        "encoder",
        OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=2
        )
    )
])

preprocessor = ColumnTransformer([
    (
        "numeric",
        numeric_pipeline,
        numeric_features
    ),
    (
        "categorical",
        categorical_pipeline,
        categorical_features
    )
])

# LightGBM regression model
lgbm_model = LGBMRegressor(
    objective="regression_l1",
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    verbosity=-1,
)

model_pipeline = Pipeline([
    (
        "preprocessor",
        preprocessor
    ),
    (
        "model",
        lgbm_model
    )
])

# Log transformation handles the highly skewed target
model = TransformedTargetRegressor(
    regressor=model_pipeline,
    func=np.log1p,
    inverse_func=np.expm1,
    check_inverse=False
)

print("\nTraining improved LightGBM model...")

model.fit(
    X_train,
    y_train
)


def evaluate_model(name, actual, predicted):
    predicted = np.maximum(
        np.asarray(predicted),
        0
    )

    mae = mean_absolute_error(
        actual,
        predicted
    )

    median_error = median_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    r2 = r2_score(
        actual,
        predicted
    )

    print(f"\n{name}")
    print(f"MAE: {mae:.2f} days")
    print(
        f"Median Absolute Error: "
        f"{median_error:.2f} days"
    )
    print(f"RMSE: {rmse:.2f} days")
    print(f"R-squared: {r2:.3f}")

    return predicted


validation_prediction = model.predict(
    X_validation
)

test_prediction = model.predict(
    X_test
)

evaluate_model(
    "Validation - Improved LightGBM",
    y_validation,
    validation_prediction
)

evaluate_model(
    "Validation - Category Median Baseline",
    y_validation,
    validation_baseline
)

evaluate_model(
    "Test - Improved LightGBM",
    y_test,
    test_prediction
)

evaluate_model(
    "Test - Category Median Baseline",
    y_test,
    test_baseline
)

# Save test predictions
predictions = test[
    [
        "permit_number",
        "filed_year",
        "permit_category",
        "days_to_issue",
    ]
].copy()

predictions["predicted_days"] = np.maximum(
    test_prediction,
    0
)

predictions["baseline_days"] = (
    test_baseline.values
)

predictions.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nSaved predictions to:")
print(OUTPUT_PATH)

# Category-level test evaluation
print("\nTest performance by category:")

category_results = []

for category, group in predictions.groupby(
    "permit_category"
):
    actual = group["days_to_issue"]
    predicted = group["predicted_days"]
    baseline = group["baseline_days"]

    model_mae = mean_absolute_error(
        actual,
        predicted
    )

    baseline_mae = mean_absolute_error(
        actual,
        baseline
    )

    improvement = (
        (baseline_mae - model_mae)
        / baseline_mae
        * 100
        if baseline_mae != 0
        else 0
    )

    category_results.append({
        "permit_category": category,
        "test_rows": len(group),
        "actual_median_days": actual.median(),
        "actual_p90_days": actual.quantile(0.90),
        "lgbm_mae": round(model_mae, 2),
        "baseline_mae": round(baseline_mae, 2),
        "improvement_percent": round(
            improvement,
            2
        ),
    })

category_results = pd.DataFrame(
    category_results
)

print(
    category_results
    .sort_values(
        "test_rows",
        ascending=False
    )
    .to_string(index=False)
)



print("\nValidation performance by category:")

validation_results = validation[
    [
        "permit_number",
        "permit_category",
        "days_to_issue",
    ]
].copy()

validation_results["predicted_days"] = np.maximum(
    validation_prediction,
    0
)

validation_results["baseline_days"] = (
    validation_baseline.values
)

validation_category_results = []

for category, group in validation_results.groupby(
    "permit_category"
):
    model_mae = mean_absolute_error(
        group["days_to_issue"],
        group["predicted_days"]
    )

    baseline_mae = mean_absolute_error(
        group["days_to_issue"],
        group["baseline_days"]
    )

    validation_category_results.append({
        "permit_category": category,
        "validation_rows": len(group),
        "lgbm_mae": round(model_mae, 2),
        "baseline_mae": round(baseline_mae, 2),
        "improvement_percent": round(
            (baseline_mae - model_mae)
            / baseline_mae
            * 100,
            2
        ),
    })

print(
    pd.DataFrame(validation_category_results)
    .sort_values(
        "validation_rows",
        ascending=False
    )
    .to_string(index=False)
)