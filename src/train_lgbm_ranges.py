from pathlib import Path

import numpy as np
import pandas as pd

import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from lightgbm import LGBMRegressor


INPUT_PATH = Path(
    "data/processed/sf_modeling_workload.csv"
)

OUTPUT_PATH = Path(
    "data/processed/lgbm_processing_ranges_test.csv"
)


print("Loading workload-enhanced data...")

df = pd.read_csv(
    INPUT_PATH,
    low_memory=False
)

df.columns = [
    column.strip().lower().replace(" ", "_")
    for column in df.columns
]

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

# Keep valid records in the core period
df = df[
    df["filed_year"].between(2005, 2024)
    & df["days_to_issue"].notna()
    & (df["days_to_issue"] >= 0)
].copy()

# Focus the ML range model on non-OTC permits
df = df[
    df["permit_category"] != "Over-the-counter"
].copy()

print("Non-OTC rows:", len(df))
print(
    "Unique permits:",
    df["permit_number"].nunique()
)

# Convert numeric fields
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
    "prior_3m_category_median",
    "prior_12m_category_median",
    "prior_3m_permit_volume",
    "prior_12m_permit_volume",
]

for column in numeric_source_columns:
    if column in df.columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

# Convert ADU to binary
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

# Project-size change features
df["story_change"] = (
    df["number_of_proposed_stories"]
    - df["number_of_existing_stories"]
)

df["unit_change"] = (
    df["proposed_units"]
    - df["existing_units"]
)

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

# Missing-value indicators for categorical variables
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

all_features = (
    categorical_features
    + numeric_features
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

X_train = train[all_features]
y_train = train["days_to_issue"]

X_validation = validation[all_features]
y_validation = validation["days_to_issue"]

X_test = test[all_features]
y_test = test["days_to_issue"]


def create_preprocessor():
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

    return ColumnTransformer([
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


def train_quantile_model(alpha):
    model_pipeline = Pipeline([
        (
            "preprocessor",
            create_preprocessor()
        ),
        (
            "model",
            LGBMRegressor(
                objective="quantile",
                alpha=alpha,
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
        )
    ])

    model_pipeline.fit(
        X_train,
        y_train
    )

    return model_pipeline


def pinball_loss(actual, predicted, alpha):
    error = actual - predicted

    return np.mean(
        np.where(
            error >= 0,
            alpha * error,
            (alpha - 1) * error
        )
    )


def evaluate_range(
    name,
    actual,
    p50,
    p90
):
    p50 = np.maximum(p50, 0)
    p90 = np.maximum(p90, p50)

    p50_mae = mean_absolute_error(
        actual,
        p50
    )

    p90_coverage = np.mean(
        actual <= p90
    )

    p90_loss = pinball_loss(
        actual,
        p90,
        alpha=0.90
    )

    median_width = np.median(
        p90 - p50
    )

    mean_width = np.mean(
        p90 - p50
    )

    print(f"\n{name}")
    print(
        f"P50 MAE: {p50_mae:.2f} days"
    )
    print(
        f"P90 coverage: "
        f"{p90_coverage * 100:.2f}%"
    )
    print(
        f"P90 pinball loss: "
        f"{p90_loss:.2f}"
    )
    print(
        f"Median range width: "
        f"{median_width:.2f} days"
    )
    print(
        f"Mean range width: "
        f"{mean_width:.2f} days"
    )


print("\nTraining P50 model...")
p50_model = train_quantile_model(
    alpha=0.50
)

print("Training P90 model...")
p90_model = train_quantile_model(
    alpha=0.90
)

# Model predictions
validation_p50 = p50_model.predict(
    X_validation
)

validation_p90 = p90_model.predict(
    X_validation
)

test_p50 = p50_model.predict(
    X_test
)

test_p90 = p90_model.predict(
    X_test
)

# Historical category baseline ranges
category_p50 = (
    train
    .groupby("permit_category")["days_to_issue"]
    .median()
)

category_p90 = (
    train
    .groupby("permit_category")["days_to_issue"]
    .quantile(0.90)
)

validation_baseline_p50 = (
    validation["permit_category"]
    .map(category_p50)
    .fillna(train["days_to_issue"].median())
    .values
)

validation_baseline_p90 = (
    validation["permit_category"]
    .map(category_p90)
    .fillna(train["days_to_issue"].quantile(0.90))
    .values
)

test_baseline_p50 = (
    test["permit_category"]
    .map(category_p50)
    .fillna(train["days_to_issue"].median())
    .values
)

test_baseline_p90 = (
    test["permit_category"]
    .map(category_p90)
    .fillna(train["days_to_issue"].quantile(0.90))
    .values
)

# Evaluate validation ranges
evaluate_range(
    "Validation - LightGBM Quantile Range",
    y_validation,
    validation_p50,
    validation_p90
)

evaluate_range(
    "Validation - Historical Category Range",
    y_validation,
    validation_baseline_p50,
    validation_baseline_p90
)

# Evaluate test ranges
evaluate_range(
    "Test - LightGBM Quantile Range",
    y_test,
    test_p50,
    test_p90
)

evaluate_range(
    "Test - Historical Category Range",
    y_test,
    test_baseline_p50,
    test_baseline_p90
)

# Save test ranges
range_predictions = test[
    [
        "permit_number",
        "filed_year",
        "permit_category",
        "days_to_issue",
    ]
].copy()

range_predictions["predicted_p50"] = np.maximum(
    test_p50,
    0
)

range_predictions["predicted_p90"] = np.maximum(
    test_p90,
    range_predictions["predicted_p50"]
)

range_predictions["baseline_p50"] = (
    test_baseline_p50
)

range_predictions["baseline_p90"] = (
    test_baseline_p90
)

range_predictions.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nSaved range predictions to:")
print(OUTPUT_PATH)

validation_output = validation[
    ["permit_number", "permit_category", "filed_date"]
].copy()

validation_output["actual_days"] = (
    validation["days_to_issue"].to_numpy()
)

validation_output["predicted_p50"] = validation_p50

validation_output["predicted_p90"] = np.maximum(
    validation_p90,
    validation_p50
)

validation_output["range_width_days"] = (
    validation_output["predicted_p90"]
    - validation_output["predicted_p50"]
)

validation_output.to_csv(
    "data/processed/lgbm_processing_ranges_validation.csv",
    index=False
)

print(
    "Saved validation predictions to:\n"
    "data/processed/lgbm_processing_ranges_validation.csv"
)

BUNDLE_OUTPUT = (
    "data/models/lgbm_non_otc_range_bundle.joblib"
)

joblib.dump(
    {
        "model_name": "LightGBM",
        "p50_model": p50_model,
        "p90_model": p90_model,
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "feature_columns": all_features,
        "category_p50": category_p50.to_dict(),
        "category_p90": category_p90.to_dict(),
        "fallback_p50": float(
            train["days_to_issue"].median()
        ),
        "fallback_p90": float(
            train["days_to_issue"].quantile(0.90)
        ),
    },
    BUNDLE_OUTPUT,
)

print(f"Saved model bundle to:\n{BUNDLE_OUTPUT}")