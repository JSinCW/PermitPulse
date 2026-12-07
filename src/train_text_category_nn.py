import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sf_modeling_one_row.csv"
)

MODEL_DIR = PROJECT_ROOT / "data" / "models"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(42)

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

df = df[df["description"].str.len() > 0].copy()

print(f"Rows used: {len(df):,}")
print(df["permit_category"].value_counts())

X = df["description"].values
y_text = df["permit_category"].values

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_text)

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

X_train, X_validation, y_train, y_validation = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.125,
    random_state=42,
    stratify=y_train_full,
)

print(f"\nTraining rows: {len(X_train):,}")
print(f"Validation rows: {len(X_validation):,}")
print(f"Testing rows: {len(X_test):,}")

print("\nBuilding text vocabulary...")

vectorizer = tf.keras.layers.TextVectorization(
    max_tokens=30000,
    output_mode="int",
    output_sequence_length=80,
    standardize="lower_and_strip_punctuation",
    split="whitespace",
)

vectorizer.adapt(
    tf.data.Dataset
    .from_tensor_slices(X_train)
    .batch(1024)
)

vocabulary_size = len(vectorizer.get_vocabulary())
number_of_classes = len(label_encoder.classes_)

print(f"Vocabulary size: {vocabulary_size:,}")
print(f"Number of categories: {number_of_classes}")

print("\nBuilding neural-network text classifier...")

model = tf.keras.Sequential(
    [
        tf.keras.Input(
            shape=(),
            dtype=tf.string,
        ),

        vectorizer,

        tf.keras.layers.Embedding(
            input_dim=vocabulary_size,
            output_dim=64,
            mask_zero=True,
        ),

        tf.keras.layers.GlobalAveragePooling1D(),

        tf.keras.layers.Dense(
            64,
            activation="relu",
        ),

        tf.keras.layers.Dropout(0.30),

        tf.keras.layers.Dense(
            number_of_classes,
            activation="softmax",
        ),
    ]
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# Create softer class weights.
# Full balanced weights were too extreme for the rare "Other" category.
class_counts = np.bincount(
    y_train,
    minlength=number_of_classes,
)

raw_weights = (
    len(y_train)
    / (number_of_classes * class_counts)
)

# Use balanced weights, but cap extreme rare-category weights
class_weights_array = np.minimum(
    raw_weights,
    50.0,
)

class_weights = {
    int(class_id): float(class_weights_array[class_id])
    for class_id in range(number_of_classes)
}

print("\nClass weights:")
for class_id, weight in class_weights.items():
    category = label_encoder.inverse_transform([class_id])[0]
    print(f"{category}: {weight:.3f}")

train_sample_weights = np.array(
    [
        class_weights[int(class_id)]
        for class_id in y_train
    ],
    dtype=np.float32,
)

train_dataset = (
    tf.data.Dataset.from_tensor_slices(
        (
            X_train,
            y_train,
            train_sample_weights,
        )
    )
    .shuffle(
        20000,
        seed=42,
        reshuffle_each_iteration=True,
    )
    .batch(512)
    .prefetch(tf.data.AUTOTUNE)
)

validation_dataset = (
    tf.data.Dataset.from_tensor_slices(
        (
            X_validation,
            y_validation,
        )
    )
    .batch(512)
    .prefetch(tf.data.AUTOTUNE)
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True,
)

print("\nTraining neural-network text classifier...")

model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=10,
    shuffle=False,
    callbacks=[early_stopping],
)

print("\nGenerating test predictions...")

test_dataset = (
    tf.data.Dataset
    .from_tensor_slices(X_test)
    .batch(512)
    .prefetch(tf.data.AUTOTUNE)
)

probabilities = model.predict(test_dataset)

predicted_classes = np.argmax(
    probabilities,
    axis=1,
)

actual_categories = label_encoder.inverse_transform(y_test)

predicted_categories = label_encoder.inverse_transform(
    predicted_classes
)

accuracy = accuracy_score(
    actual_categories,
    predicted_categories,
)

balanced_accuracy = balanced_accuracy_score(
    actual_categories,
    predicted_categories,
)

macro_f1 = f1_score(
    actual_categories,
    predicted_categories,
    average="macro",
    zero_division=0,
)

weighted_f1 = f1_score(
    actual_categories,
    predicted_categories,
    average="weighted",
    zero_division=0,
)

print("\nNeural Network Text Classifier Results")
print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")

print("\nClassification report:")
print(
    classification_report(
        actual_categories,
        predicted_categories,
        zero_division=0,
    )
)

labels = label_encoder.classes_

print("\nConfusion matrix:")
print(
    pd.DataFrame(
        confusion_matrix(
            actual_categories,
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
            "model": "Neural Network Text Classifier",
            "test_rows": len(y_test),
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
        }
    ]
)

metrics_path = (
    OUTPUT_DIR
    / "text_category_nn_metrics.csv"
)

metrics.to_csv(
    metrics_path,
    index=False,
)

predictions = pd.DataFrame(
    {
        "description": X_test,
        "actual_category": actual_categories,
        "predicted_category": predicted_categories,
        "prediction_confidence": probabilities.max(
            axis=1
        ),
    }
)

predictions_path = (
    OUTPUT_DIR
    / "text_category_nn_predictions.csv"
)

predictions.to_csv(
    predictions_path,
    index=False,
)

model_path = (
    MODEL_DIR
    / "permit_category_text_nn.keras"
)

model.save(model_path)

encoder_path = (
    MODEL_DIR
    / "permit_category_text_nn_labels.joblib"
)

joblib.dump(
    label_encoder,
    encoder_path,
)

print("\nSaved metrics to:")
print(metrics_path)

print("\nSaved predictions to:")
print(predictions_path)

print("\nSaved neural-network model to:")
print(model_path)

print("\nSaved label encoder to:")
print(encoder_path)