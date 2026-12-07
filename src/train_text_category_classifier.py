from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "sf_modeling_one_row.csv"
MODEL_DIR = PROJECT_ROOT / "data" / "models"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


print("Loading permit descriptions...")

df = pd.read_csv(
    INPUT_PATH,
    usecols=["description", "permit_category"],
    low_memory=False,
)

df["description"] = (
    df["description"]
    .fillna("")
    .astype(str)
    .str.strip()
)

df["permit_category"] = (
    df["permit_category"]
    .fillna("Unknown")
    .astype(str)
    .str.strip()
)

# Remove rows without a usable description
df = df[df["description"].str.len() > 0].copy()

print(f"Rows used: {len(df):,}")
print("\nCategory counts:")
print(df["permit_category"].value_counts())


X = df["description"]
y = df["permit_category"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print(f"\nTraining rows: {len(X_train):,}")
print(f"Testing rows: {len(X_test):,}")

print("\nTraining TF-IDF + Logistic Regression model...")

model = Pipeline(
    steps=[
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                min_df=3,
                max_df=0.95,
                max_features=60000,
                sublinear_tf=True,
                dtype=np.float32,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                solver="saga",
                max_iter=300,
                C=2.0,
                random_state=42,
            ),
        ),
    ]
)

model.fit(X_train, y_train)

print("Generating predictions...")

predicted_categories = model.predict(X_test)
prediction_probabilities = model.predict_proba(X_test)
prediction_confidence = prediction_probabilities.max(axis=1)

accuracy = accuracy_score(y_test, predicted_categories)
balanced_accuracy = balanced_accuracy_score(y_test, predicted_categories)
macro_f1 = f1_score(
    y_test,
    predicted_categories,
    average="macro",
    zero_division=0,
)
weighted_f1 = f1_score(
    y_test,
    predicted_categories,
    average="weighted",
    zero_division=0,
)

print("\nText Category Classifier Results")
print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")

print("\nClassification report:")
print(
    classification_report(
        y_test,
        predicted_categories,
        zero_division=0,
    )
)

labels = sorted(y.unique())

print("\nConfusion matrix:")
print(
    pd.DataFrame(
        confusion_matrix(
            y_test,
            predicted_categories,
            labels=labels,
        ),
        index=labels,
        columns=labels,
    )
)

metrics = pd.DataFrame(
    [
        {
            "model": "TF-IDF Logistic Regression",
            "test_rows": len(y_test),
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
        }
    ]
)

metrics_path = OUTPUT_DIR / "text_category_classifier_metrics.csv"
metrics.to_csv(metrics_path, index=False)

predictions = pd.DataFrame(
    {
        "description": X_test.values,
        "actual_category": y_test.values,
        "predicted_category": predicted_categories,
        "prediction_confidence": prediction_confidence,
    }
)

predictions_path = OUTPUT_DIR / "text_category_test_predictions.csv"
predictions.to_csv(predictions_path, index=False)

model_path = MODEL_DIR / "permit_category_text_model.joblib"
joblib.dump(model, model_path)

print("\nSaved metrics to:")
print(metrics_path)

print("\nSaved predictions to:")
print(predictions_path)

print("\nSaved model to:")
print(model_path)