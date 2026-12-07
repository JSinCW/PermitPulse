import os
import re
import numpy as np
import pandas as pd
import joblib

from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


INPUT_FILE = (
    "data/processed/sf_modeling_workload.csv"
)

VALIDATION_OUTPUT = (
    "data/processed/otc_bucket_3class_validation_predictions.csv"
)

TEST_OUTPUT = (
    "data/processed/otc_bucket_3class_test_predictions.csv"
)

MODEL_OUTPUT = (
    "data/models/otc_bucket_classifier_bundle.joblib"
)

BUCKET_LABELS = [
    "Same day",
    "1-30 days",
    "31+ days",
]


def safe_feature_names(columns):
    output = []
    used = {}

    for column in columns:
        name = re.sub(
            r"[^A-Za-z0-9_]",
            "_",
            str(column)
        )

        if not name:
            name = "feature"

        count = used.get(name, 0)

        if count > 0:
            name = f"{name}_{count}"

        used[name] = count + 1
        output.append(name)

    return output


def evaluate_model(name, actual, predicted):
    print(f"\n{name}")
    print(f"Accuracy: {accuracy_score(actual, predicted):.4f}")
    print(
        "Balanced accuracy: "
        f"{balanced_accuracy_score(actual, predicted):.4f}"
    )
    print(
        "Macro F1: "
        f"{f1_score(actual, predicted, average='macro'):.4f}"
    )

    print("\nClassification report:")
    print(
        classification_report(
            actual,
            predicted,
            labels=[0, 1, 2],
            target_names=BUCKET_LABELS,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(
        confusion_matrix(
            actual,
            predicted,
            labels=[0, 1, 2]
        )
    )


print("Loading OTC data...")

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

df = df[
    (df["permit_category"] == "Over-the-counter")
    & df["filed_dt"].notna()
    & df["days_to_issue"].notna()
    & (df["days_to_issue"] >= 0)
].copy()


df["bucket"] = pd.cut(
    df["days_to_issue"],
    bins=[-1, 0, 30, np.inf],
    labels=BUCKET_LABELS
)

df["bucket_id"] = (
    df["bucket"].cat.codes
)

print(f"OTC rows: {len(df):,}")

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


delayed_otc = train[
    train["days_to_issue"] >= 31
].copy()

delayed_range = (
    delayed_otc["days_to_issue"]
    .quantile([0.50, 0.75, 0.90, 0.95])
)

print("\nHistorical range for OTC permits taking 31+ days:")
print(delayed_range)

delayed_range.to_csv(
    "data/processed/otc_delayed_range_summary.csv"
)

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


for frame in [train, validation, test]:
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

X_validation = X_validation.reindex(
    columns=X_train.columns,
    fill_value=0
)

X_test = X_test.reindex(
    columns=X_train.columns,
    fill_value=0
)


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


# Save the original one-hot feature layout and imputation values
dummy_columns = X_train.columns.tolist()

training_medians = (
    X_train.median().to_dict()
)

# Make feature names safe for LightGBM
safe_names = safe_feature_names(
    X_train.columns
)

X_train.columns = safe_names
X_validation.columns = safe_names
X_test.columns = safe_names


y_train = train["bucket_id"].to_numpy()
y_validation = validation["bucket_id"].to_numpy()
y_test = test["bucket_id"].to_numpy()


print("\nTraining OTC bucket classifier...")

model = LGBMClassifier(
    objective="multiclass",
    num_class=3,
    n_estimators=350,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=100,
    subsample=0.85,
    colsample_bytree=0.85,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
    verbosity=-1,
)

model.fit(
    X_train,
    y_train
)

os.makedirs(
    os.path.dirname(MODEL_OUTPUT),
    exist_ok=True
)

model_bundle = {
    "model": model,
    "bucket_labels": BUCKET_LABELS,
    "categorical_features": categorical_features,
    "numeric_features": numeric_features,
    "feature_columns": feature_columns,
    "dummy_columns": dummy_columns,
    "safe_feature_names": safe_names,
    "training_medians": training_medians,
}

joblib.dump(
    model_bundle,
    MODEL_OUTPUT
)

print(
    f"\nSaved deployable OTC bucket model to:\n"
    f"{MODEL_OUTPUT}"
)

validation_predictions = model.predict(
    X_validation
).astype(int)

test_predictions = model.predict(
    X_test
).astype(int)

validation_probabilities = (
    model.predict_proba(X_validation)
)

test_probabilities = (
    model.predict_proba(X_test)
)


evaluate_model(
    "Validation - OTC Bucket Classifier",
    y_validation,
    validation_predictions
)

evaluate_model(
    "Test - OTC Bucket Classifier",
    y_test,
    test_predictions
)


# Majority-class baseline
majority_class = (
    pd.Series(y_train).mode().iloc[0]
)

validation_baseline = np.full(
    len(validation),
    majority_class
)

test_baseline = np.full(
    len(test),
    majority_class
)

evaluate_model(
    "Validation - Majority Baseline",
    y_validation,
    validation_baseline
)

evaluate_model(
    "Test - Majority Baseline",
    y_test,
    test_baseline
)


def save_predictions(
    frame,
    actual,
    predicted,
    probabilities,
    output_file
):
    output = frame[
        [
            "permit_number",
            "permit_category",
            "filed_date",
            "days_to_issue",
        ]
    ].copy()

    output = output.rename(
        columns={
            "days_to_issue": "actual_days"
        }
    )

    output["actual_bucket"] = [
        BUCKET_LABELS[value]
        for value in actual
    ]

    output["predicted_bucket"] = [
        BUCKET_LABELS[value]
        for value in predicted
    ]

    output["prediction_confidence"] = (
        probabilities.max(axis=1)
    )

    for index, label in enumerate(BUCKET_LABELS):
        safe_label = (
            label.lower()
            .replace(" ", "_")
            .replace("+", "plus")
            .replace("-", "_")
        )

        output[
            f"probability_{safe_label}"
        ] = probabilities[:, index]

    output.to_csv(
        output_file,
        index=False
    )


save_predictions(
    validation,
    y_validation,
    validation_predictions,
    validation_probabilities,
    VALIDATION_OUTPUT
)

save_predictions(
    test,
    y_test,
    test_predictions,
    test_probabilities,
    TEST_OUTPUT
)

print(
    f"\nSaved validation predictions to:\n"
    f"{VALIDATION_OUTPUT}"
)

print(
    f"\nSaved test predictions to:\n"
    f"{TEST_OUTPUT}"
)