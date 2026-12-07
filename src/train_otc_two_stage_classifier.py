import os
import re
import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


INPUT_FILE = "data/processed/sf_modeling_workload.csv"

VALIDATION_OUTPUT = (
    "data/processed/otc_two_stage_validation_predictions.csv"
)

TEST_OUTPUT = (
    "data/processed/otc_two_stage_test_predictions.csv"
)

MODEL_OUTPUT = (
    "data/models/otc_bucket_two_stage_bundle.joblib"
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
        name = re.sub(r"[^A-Za-z0-9_]", "_", str(column))

        if not name:
            name = "feature"

        count = used.get(name, 0)

        if count > 0:
            name = f"{name}_{count}"

        used[name] = count + 1
        output.append(name)

    return output


def evaluate_multiclass(name, actual, predicted):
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
    print(confusion_matrix(actual, predicted, labels=[0, 1, 2]))


def evaluate_binary(name, actual, predicted, target_names):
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
            labels=[0, 1],
            target_names=target_names,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(actual, predicted, labels=[0, 1]))


print("Loading OTC data...")

df = pd.read_csv(
    INPUT_FILE,
    low_memory=False
)

df["permit_number"] = df["permit_number"].astype("string")

df["filed_dt"] = pd.to_datetime(
    df["filed_date"],
    errors="coerce"
)

df["filed_year_model"] = df["filed_dt"].dt.year
df["filed_month_model"] = df["filed_dt"].dt.month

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

df["bucket_id"] = df["bucket"].cat.codes

print(f"OTC rows: {len(df):,}")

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


# -------------------------------------------------
# Features
# -------------------------------------------------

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


# -------------------------------------------------
# One-hot encoding
# -------------------------------------------------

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


# Save exact raw feature layout
dummy_columns = X_train.columns.tolist()

training_medians = {}

for column in X_train.columns:
    median_value = X_train[column].median()

    if pd.isna(median_value):
        median_value = 0

    training_medians[column] = median_value

    X_train[column] = X_train[column].fillna(median_value)
    X_validation[column] = X_validation[column].fillna(median_value)
    X_test[column] = X_test[column].fillna(median_value)


safe_names = safe_feature_names(X_train.columns)

X_train.columns = safe_names
X_validation.columns = safe_names
X_test.columns = safe_names


# -------------------------------------------------
# Targets
# -------------------------------------------------

y_train_bucket = train["bucket_id"].to_numpy()
y_validation_bucket = validation["bucket_id"].to_numpy()
y_test_bucket = test["bucket_id"].to_numpy()

# Stage 1:
# 0 = Same day
# 1 = Delayed, meaning 1-30 or 31+
y_train_stage1 = (
    y_train_bucket != 0
).astype(int)

y_validation_stage1 = (
    y_validation_bucket != 0
).astype(int)

y_test_stage1 = (
    y_test_bucket != 0
).astype(int)

# Stage 2:
# Only delayed training records
# 0 = 1-30 days
# 1 = 31+ days
delayed_train_mask = y_train_bucket != 0

X_train_stage2 = X_train.loc[delayed_train_mask]
y_train_stage2 = (
    y_train_bucket[delayed_train_mask] == 2
).astype(int)


# -------------------------------------------------
# Stage 1 model: Same day vs delayed
# -------------------------------------------------

print("\nTraining Stage 1 model: Same day vs delayed...")

stage1_model = LGBMClassifier(
    objective="binary",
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

stage1_model.fit(
    X_train,
    y_train_stage1
)


# -------------------------------------------------
# Stage 2 model: 1-30 vs 31+
# -------------------------------------------------

print("Training Stage 2 model: 1-30 vs 31+...")

stage2_model = LGBMClassifier(
    objective="binary",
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

stage2_model.fit(
    X_train_stage2,
    y_train_stage2
)


# -------------------------------------------------
# Predictions
# -------------------------------------------------

stage1_validation_pred = (
    stage1_model.predict(X_validation)
    .astype(int)
)

stage1_test_pred = (
    stage1_model.predict(X_test)
    .astype(int)
)

stage1_validation_prob = (
    stage1_model.predict_proba(X_validation)
)

stage1_test_prob = (
    stage1_model.predict_proba(X_test)
)

stage2_validation_pred = (
    stage2_model.predict(X_validation)
    .astype(int)
)

stage2_test_pred = (
    stage2_model.predict(X_test)
    .astype(int)
)

stage2_validation_prob = (
    stage2_model.predict_proba(X_validation)
)

stage2_test_prob = (
    stage2_model.predict_proba(X_test)
)


# -------------------------------------------------
# Evaluate each stage
# -------------------------------------------------

evaluate_binary(
    "Validation - Stage 1: Same day vs delayed",
    y_validation_stage1,
    stage1_validation_pred,
    ["Same day", "Delayed"]
)

evaluate_binary(
    "Test - Stage 1: Same day vs delayed",
    y_test_stage1,
    stage1_test_pred,
    ["Same day", "Delayed"]
)


validation_delayed_mask = y_validation_bucket != 0
test_delayed_mask = y_test_bucket != 0

evaluate_binary(
    "Validation - Stage 2: Delayed bucket",
    (y_validation_bucket[validation_delayed_mask] == 2).astype(int),
    stage2_validation_pred[validation_delayed_mask],
    ["1-30 days", "31+ days"]
)

evaluate_binary(
    "Test - Stage 2: Delayed bucket",
    (y_test_bucket[test_delayed_mask] == 2).astype(int),
    stage2_test_pred[test_delayed_mask],
    ["1-30 days", "31+ days"]
)


# -------------------------------------------------
# Reconstruct the final 3-class prediction
# -------------------------------------------------

def combine_predictions(stage1_pred, stage1_prob, stage2_pred, stage2_prob):
    final_prediction = np.where(
        stage1_pred == 0,
        0,
        np.where(stage2_pred == 0, 1, 2)
    )

    probability_same_day = stage1_prob[:, 0]
    probability_1_30 = stage1_prob[:, 1] * stage2_prob[:, 0]
    probability_31_plus = stage1_prob[:, 1] * stage2_prob[:, 1]

    probabilities = np.column_stack([
        probability_same_day,
        probability_1_30,
        probability_31_plus,
    ])

    confidence = probabilities.max(axis=1)

    return final_prediction, probabilities, confidence


validation_final_pred, validation_final_prob, validation_confidence = (
    combine_predictions(
        stage1_validation_pred,
        stage1_validation_prob,
        stage2_validation_pred,
        stage2_validation_prob,
    )
)

test_final_pred, test_final_prob, test_confidence = (
    combine_predictions(
        stage1_test_pred,
        stage1_test_prob,
        stage2_test_pred,
        stage2_test_prob,
    )
)


evaluate_multiclass(
    "Validation - Two-stage 3-class model",
    y_validation_bucket,
    validation_final_pred
)

evaluate_multiclass(
    "Test - Two-stage 3-class model",
    y_test_bucket,
    test_final_pred
)


# -------------------------------------------------
# Save predictions
# -------------------------------------------------

def save_predictions(
    frame,
    actual,
    predicted,
    probabilities,
    confidence,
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

    output["prediction_confidence"] = confidence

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
    y_validation_bucket,
    validation_final_pred,
    validation_final_prob,
    validation_confidence,
    VALIDATION_OUTPUT
)

save_predictions(
    test,
    y_test_bucket,
    test_final_pred,
    test_final_prob,
    test_confidence,
    TEST_OUTPUT
)


# -------------------------------------------------
# Save deployable two-stage bundle
# -------------------------------------------------

os.makedirs(
    os.path.dirname(MODEL_OUTPUT),
    exist_ok=True
)

model_bundle = {
    "stage1_model": stage1_model,
    "stage2_model": stage2_model,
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
    f"\nSaved validation predictions to:\n"
    f"{VALIDATION_OUTPUT}"
)

print(
    f"\nSaved test predictions to:\n"
    f"{TEST_OUTPUT}"
)

print(
    f"\nSaved deployable two-stage model to:\n"
    f"{MODEL_OUTPUT}"
)