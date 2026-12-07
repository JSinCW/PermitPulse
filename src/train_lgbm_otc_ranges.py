import re
import os
import numpy as np
import pandas as pd

from lightgbm import LGBMRegressor


INPUT_FILE = (
    "data/processed/sf_modeling_workload.csv"
)

OUTPUT_FILE = (
    "data/processed/lgbm_otc_ranges_test.csv"
)

VALIDATION_OUTPUT_FILE = (
    "data/processed/lgbm_otc_ranges_validation.csv"
)


def pinball_loss(actual, prediction, quantile=0.90):
    error = actual - prediction

    return np.mean(
        np.maximum(
            quantile * error,
            (quantile - 1) * error
        )
    )


def calculate_metrics(actual, p50, p90):
    upper = np.maximum(p90, p50)

    return {
        "p50_mae": np.mean(
            np.abs(actual - p50)
        ),
        "p90_coverage_pct": np.mean(
            actual <= upper
        ) * 100,
        "p90_pinball_loss": pinball_loss(
            actual,
            upper
        ),
        "median_range_width": np.median(
            upper - p50
        ),
        "mean_range_width": np.mean(
            upper - p50
        ),
    }


def print_metrics(name, actual, p50, p90):
    metrics = calculate_metrics(
        actual,
        p50,
        p90
    )

    print(f"\n{name}")

    for key, value in metrics.items():
        print(f"{key}: {value:.2f}")


print("Loading workload-enhanced data...")

df = pd.read_csv(
    INPUT_FILE,
    low_memory=False
)

df["permit_number"] = (
    df["permit_number"].astype("string")
)

df["filed_dt"] = pd.to_datetime(
    df["filed_date"],
    errors="coerce"
)

df["filed_year_model"] = (
    df["filed_dt"].dt.year
)

df["filed_month_model"] = (
    df["filed_dt"].dt.month
)

df["days_to_issue"] = pd.to_numeric(
    df["days_to_issue"],
    errors="coerce"
)

# Keep only OTC permits.
df = df[
    (df["permit_category"] == "Over-the-counter")
    & df["filed_dt"].notna()
    & df["days_to_issue"].notna()
    & (df["days_to_issue"] >= 0)
].copy()

print(f"OTC rows: {len(df):,}")
print(
    f"Unique permits: "
    f"{df['permit_number'].nunique():,}"
)


# Chronological split
train = df[
    df["filed_year_model"] <= 2019
].copy()

validation = df[
    df["filed_year_model"].between(2020, 2021)
].copy()

test = df[
    df["filed_year_model"].between(2022, 2024)
].copy()

print("\nChronological split:")
print(f"Training rows: {len(train):,}")
print(f"Validation rows: {len(validation):,}")
print(f"Testing rows: {len(test):,}")


categorical_features = [
    "permit_type",
    "permit_type_definition",
    "existing_use",
    "proposed_use",
    "application_submission_method",
    "neighborhoods_-_analysis_boundaries",
    "zipcode",
    "supervisor_district",
    "adu",
]

numeric_features = [
    "estimated_cost",
    "existing_units",
    "proposed_units",
    "plansets",
    "number_of_existing_stories",
    "number_of_proposed_stories",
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

    "filed_year_model",
    "filed_month_model",
]

categorical_features = [
    column
    for column in categorical_features
    if column in df.columns
]

numeric_features = [
    column
    for column in numeric_features
    if column in df.columns
]

feature_columns = (
    categorical_features
    + numeric_features
)


# Prepare categorical fields.
for frame in [train, validation, test]:
    for column in categorical_features:
        frame[column] = (
            frame[column]
            .astype("string")
            .fillna("__MISSING__")
            .astype(str)
        )


# Prepare numeric fields.
for frame in [train, validation, test]:
    for column in numeric_features:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce"
        )


# One-hot encode using training data only.
X_train = pd.get_dummies(
    train[feature_columns],
    columns=categorical_features,
    dummy_na=True
)

X_validation = pd.get_dummies(
    validation[feature_columns],
    columns=categorical_features,
    dummy_na=True
)

X_test = pd.get_dummies(
    test[feature_columns],
    columns=categorical_features,
    dummy_na=True
)

# Match validation/test columns to training columns.
X_validation = X_validation.reindex(
    columns=X_train.columns,
    fill_value=0
)

X_test = X_test.reindex(
    columns=X_train.columns,
    fill_value=0
)

def make_safe_feature_names(columns):
    safe_names = []
    used_names = {}

    for column in columns:
        name = re.sub(
            r"[^A-Za-z0-9_]",
            "_",
            str(column)
        )

        if not name:
            name = "feature"

        if name[0].isdigit():
            name = "feature_" + name

        count = used_names.get(name, 0)

        if count > 0:
            unique_name = f"{name}_{count}"
        else:
            unique_name = name

        used_names[name] = count + 1
        safe_names.append(unique_name)

    return safe_names


safe_names = make_safe_feature_names(
    X_train.columns
)

X_train.columns = safe_names
X_validation.columns = safe_names
X_test.columns = safe_names


# Fill numeric missing values using training medians.
for column in X_train.columns:
    if X_train[column].isna().any():
        median_value = X_train[column].median()

        X_train[column] = (
            X_train[column].fillna(median_value)
        )

        X_validation[column] = (
            X_validation[column].fillna(median_value)
        )

        X_test[column] = (
            X_test[column].fillna(median_value)
        )


y_train = train["days_to_issue"].to_numpy()
y_validation = validation["days_to_issue"].to_numpy()
y_test = test["days_to_issue"].to_numpy()


print("\nTraining OTC P50 model...")

p50_model = LGBMRegressor(
    objective="quantile",
    alpha=0.50,
    n_estimators=500,
    learning_rate=0.04,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=100,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    verbosity=-1,
)

p50_model.fit(
    X_train,
    y_train
)


print("Training OTC P90 model...")

p90_model = LGBMRegressor(
    objective="quantile",
    alpha=0.90,
    n_estimators=500,
    learning_rate=0.04,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=100,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    verbosity=-1,
)

p90_model.fit(
    X_train,
    y_train
)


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


print_metrics(
    "Validation - OTC LightGBM",
    y_validation,
    validation_p50,
    validation_p90
)

print_metrics(
    "Test - OTC LightGBM",
    y_test,
    test_p50,
    test_p90
)


# Create the calibrated historical baseline.
historical_p50 = np.quantile(
    y_train,
    0.50
)

historical_p90 = np.quantile(
    y_train,
    0.90
)

validation_residuals = (
    y_validation - historical_p90
)

calibration_adjustment = max(
    0,
    np.quantile(
        validation_residuals,
        0.90
    )
)

calibrated_historical_p90 = (
    historical_p90
    + calibration_adjustment
)

validation_baseline_p50 = np.full(
    len(validation),
    historical_p50
)

validation_baseline_p90 = np.full(
    len(validation),
    calibrated_historical_p90
)

test_baseline_p50 = np.full(
    len(test),
    historical_p50
)

test_baseline_p90 = np.full(
    len(test),
    calibrated_historical_p90
)

print(
    f"\nCalibrated historical P90: "
    f"{calibrated_historical_p90:.2f} days"
)

print_metrics(
    "Validation - Calibrated Historical OTC Range",
    y_validation,
    validation_baseline_p50,
    validation_baseline_p90
)

print_metrics(
    "Test - Calibrated Historical OTC Range",
    y_test,
    test_baseline_p50,
    test_baseline_p90
)


# Save validation predictions.
validation_output = validation[
    [
        "permit_number",
        "permit_category",
        "filed_date",
    ]
].copy()

validation_output["actual_days"] = y_validation
validation_output["lgbm_p50_days"] = validation_p50
validation_output["lgbm_p90_days"] = np.maximum(
    validation_p90,
    validation_p50
)

validation_output["baseline_p50_days"] = (
    validation_baseline_p50
)

validation_output["baseline_p90_days"] = (
    validation_baseline_p90
)

validation_output.to_csv(
    VALIDATION_OUTPUT_FILE,
    index=False
)


# Save test predictions.
test_output = test[
    [
        "permit_number",
        "permit_category",
        "filed_date",
    ]
].copy()

test_output["actual_days"] = y_test
test_output["lgbm_p50_days"] = test_p50
test_output["lgbm_p90_days"] = np.maximum(
    test_p90,
    test_p50
)

test_output["baseline_p50_days"] = (
    test_baseline_p50
)

test_output["baseline_p90_days"] = (
    test_baseline_p90
)

test_output["lgbm_range_width_days"] = (
    test_output["lgbm_p90_days"]
    - test_output["lgbm_p50_days"]
)

test_output["baseline_range_width_days"] = (
    test_output["baseline_p90_days"]
    - test_output["baseline_p50_days"]
)

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

test_output.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    f"\nSaved OTC validation predictions to:\n"
    f"{VALIDATION_OUTPUT_FILE}"
)

print(
    f"\nSaved OTC test predictions to:\n"
    f"{OUTPUT_FILE}"
)