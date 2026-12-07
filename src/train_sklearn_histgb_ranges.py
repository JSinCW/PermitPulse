import os
import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


INPUT_FILE = "data/processed/sf_modeling_workload.csv"
OUTPUT_FILE = "data/processed/sklearn_histgb_ranges_test.csv"


def pinball_loss(y_true, y_pred, quantile):
    error = y_true - y_pred
    return np.mean(np.maximum(quantile * error, (quantile - 1) * error))


def evaluate_range(name, data, p50, p90):
    y = data["days_to_issue"].to_numpy()

    # Prevent quantile crossing
    upper = np.maximum(p90, p50)

    print(f"\n{name}")
    print(f"P50 MAE: {mean_absolute_error(y, p50):.2f} days")
    print(f"P50 Median Absolute Error: "
          f"{np.median(np.abs(y - p50)):.2f} days")
    print(f"P90 coverage: {np.mean(y <= upper) * 100:.2f}%")
    print(f"P90 pinball loss: "
          f"{pinball_loss(y, upper, 0.90):.2f}")
    print(f"Median range width: "
          f"{np.median(upper - p50):.2f} days")
    print(f"Mean range width: "
          f"{np.mean(upper - p50):.2f} days")


def category_baseline(train_data, target_data):
    category_stats = (
        train_data.groupby("permit_category")["days_to_issue"]
        .agg(
            category_p50=lambda x: x.quantile(0.50),
            category_p90=lambda x: x.quantile(0.90)
        )
    )

    global_p50 = train_data["days_to_issue"].quantile(0.50)
    global_p90 = train_data["days_to_issue"].quantile(0.90)

    result = target_data["permit_category"].map(category_stats["category_p50"])
    upper = target_data["permit_category"].map(category_stats["category_p90"])

    result = result.fillna(global_p50).to_numpy()
    upper = upper.fillna(global_p90).to_numpy()

    return result, upper


print("Loading workload-enhanced data...")
df = pd.read_csv(INPUT_FILE, low_memory=False)

df["filed_dt"] = pd.to_datetime(df["filed_date"], errors="coerce")
df["filed_year_model"] = df["filed_dt"].dt.year
df["filed_month_model"] = df["filed_dt"].dt.month

df["days_to_issue"] = pd.to_numeric(
    df["days_to_issue"], errors="coerce"
)

df = df[
    (df["permit_category"] != "Over-the-counter")
    & df["filed_dt"].notna()
    & df["days_to_issue"].notna()
].copy()

df = df[df["days_to_issue"] >= 0].copy()

print(f"Non-OTC rows: {len(df):,}")
print(f"Unique permits: {df['permit_number'].nunique():,}")

train = df[df["filed_year_model"] <= 2019].copy()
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
    "permit_category",
    "existing_use",
    "proposed_use",
    "application_submission_method",
    "neighborhoods_-_analysis_boundaries",
    "zipcode",
    "supervisor_district",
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
    c for c in categorical_features if c in df.columns
]

numeric_features = [
    c for c in numeric_features if c in df.columns
]

feature_columns = categorical_features + numeric_features

for frame in (train, validation, test):
    for column in categorical_features:
        frame[column] = (
            frame[column]
            .astype("string")
            .fillna("__MISSING__")
            .astype(str)
        )

    for column in numeric_features:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce"
        )


preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median"))
            ]),
            numeric_features,
        ),
        (
            "categorical",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    )
                ),
            ]),
            categorical_features,
        ),
    ]
)


def create_model(quantile):
    model = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=quantile,
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


X_train = train[feature_columns]
X_validation = validation[feature_columns]
X_test = test[feature_columns]

y_train = train["days_to_issue"]
y_validation = validation["days_to_issue"]
y_test = test["days_to_issue"]


print("\nTraining scikit-learn P50 model...")
p50_model = create_model(0.50)
p50_model.fit(X_train, y_train)

print("Training scikit-learn P90 model...")
p90_model = create_model(0.90)
p90_model.fit(X_train, y_train)


validation_p50 = p50_model.predict(X_validation)
validation_p90 = p90_model.predict(X_validation)

test_p50 = p50_model.predict(X_test)
test_p90 = p90_model.predict(X_test)


evaluate_range(
    "Validation - scikit-learn HistGradientBoosting",
    validation,
    validation_p50,
    validation_p90,
)

evaluate_range(
    "Test - scikit-learn HistGradientBoosting",
    test,
    test_p50,
    test_p90,
)


validation_base_p50, validation_base_p90 = category_baseline(
    train, validation
)

test_base_p50, test_base_p90 = category_baseline(
    train, test
)

evaluate_range(
    "Validation - Historical Category Range",
    validation,
    validation_base_p50,
    validation_base_p90,
)

evaluate_range(
    "Test - Historical Category Range",
    test,
    test_base_p50,
    test_base_p90,
)


output = test[
    ["permit_number", "permit_category", "filed_date"]
].copy()

output["actual_days"] = test["days_to_issue"].to_numpy()
output["sklearn_p50_days"] = test_p50
output["sklearn_p90_days"] = np.maximum(test_p90, test_p50)
output["range_width_days"] = (
    output["sklearn_p90_days"]
    - output["sklearn_p50_days"]
)

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
output.to_csv(OUTPUT_FILE, index=False)

print(f"\nSaved predictions to:\n{OUTPUT_FILE}")


validation_output = validation[
    ["permit_number", "permit_category", "filed_date"]
].copy()

validation_output["actual_days"] = (
    validation["days_to_issue"].to_numpy()
)

validation_output["sklearn_p50_days"] = validation_p50

validation_output["sklearn_p90_days"] = np.maximum(
    validation_p90,
    validation_p50
)

validation_output["range_width_days"] = (
    validation_output["sklearn_p90_days"]
    - validation_output["sklearn_p50_days"]
)

validation_output.to_csv(
    "data/processed/sklearn_histgb_ranges_validation.csv",
    index=False
)

print(
    "Saved validation predictions to:\n"
    "data/processed/sklearn_histgb_ranges_validation.csv"
)

BUNDLE_OUTPUT = (
    "data/models/histgb_non_otc_range_bundle.joblib"
)

joblib.dump(
    {
        "model_name": "HistGradientBoosting",
        "p50_model": p50_model,
        "p90_model": p90_model,
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "feature_columns": feature_columns,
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