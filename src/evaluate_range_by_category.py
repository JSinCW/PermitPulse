import os
import numpy as np
import pandas as pd


DATA_FILE = "data/processed/sf_modeling_workload.csv"

LGBM_FILE = (
    "data/processed/lgbm_processing_ranges_validation.csv"
)

SKLEARN_FILE = (
    "data/processed/sklearn_histgb_ranges_validation.csv"
)

OUTPUT_FILE = (
    "data/processed/"
    "range_category_comparison_validation_with_baseline.csv"
)


def find_column(columns, candidates, keyword):
    columns = list(columns)

    for candidate in candidates:
        if candidate in columns:
            return candidate

    matches = [
        column for column in columns
        if keyword.lower() in column.lower()
    ]

    if matches:
        return matches[0]

    raise ValueError(
        f"Could not find a column containing '{keyword}'. "
        f"Available columns: {columns}"
    )


def load_predictions(file_path, model_name):
    print(f"Loading {model_name} predictions...")

    df = pd.read_csv(file_path)

    actual_column = find_column(
        df.columns,
        ["actual_days", "days_to_issue"],
        "actual"
    )

    p50_column = find_column(
        df.columns,
        [
            "predicted_p50",
            "sklearn_p50_days",
            "lgbm_p50_days",
            "p50_prediction",
            "p50_days",
            "p50_pred",
        ],
        "p50"
    )

    p90_column = find_column(
        df.columns,
        [
            "predicted_p90",
            "sklearn_p90_days",
            "lgbm_p90_days",
            "p90_prediction",
            "p90_days",
            "p90_pred",
        ],
        "p90"
    )

    result = df[
        ["permit_number", "permit_category"]
    ].copy()

    result["permit_number"] = (
        result["permit_number"].astype("string")
    )

    result["actual_days"] = pd.to_numeric(
        df[actual_column],
        errors="coerce"
    )

    result["p50"] = pd.to_numeric(
        df[p50_column],
        errors="coerce"
    )

    result["p90"] = pd.to_numeric(
        df[p90_column],
        errors="coerce"
    )

    result["model"] = model_name

    result = result.dropna(
        subset=[
            "permit_number",
            "permit_category",
            "actual_days",
            "p50",
            "p90",
        ]
    )

    print(f"Rows loaded: {len(result):,}")

    return result


def pinball_loss(actual, prediction, quantile=0.90):
    error = actual - prediction

    return np.mean(
        np.maximum(
            quantile * error,
            (quantile - 1) * error
        )
    )


def calculate_metrics(predictions):
    results = []

    for (model, category), group in predictions.groupby(
        ["model", "permit_category"]
    ):
        actual = group["actual_days"].to_numpy()
        p50 = group["p50"].to_numpy()
        p90 = group["p90"].to_numpy()

        upper_bound = np.maximum(p90, p50)

        results.append({
            "model": model,
            "permit_category": category,
            "rows": len(group),
            "p50_mae": np.mean(
                np.abs(actual - p50)
            ),
            "p90_coverage_pct": np.mean(
                actual <= upper_bound
            ) * 100,
            "p90_pinball_loss": pinball_loss(
                actual,
                upper_bound
            ),
            "median_range_width": np.median(
                upper_bound - p50
            ),
            "mean_range_width": np.mean(
                upper_bound - p50
            ),
        })

    return pd.DataFrame(results)


print("Loading validation prediction files...")

lightgbm_predictions = load_predictions(
    LGBM_FILE,
    "LightGBM"
)

sklearn_predictions = load_predictions(
    SKLEARN_FILE,
    "HistGradientBoosting"
)

model_predictions = pd.concat(
    [
        lightgbm_predictions,
        sklearn_predictions,
    ],
    ignore_index=True
)

print("\nRows by model:")
print(
    model_predictions["model"].value_counts()
)


print("\nCreating historical category baseline...")

history = pd.read_csv(
    DATA_FILE,
    low_memory=False
)

history["permit_number"] = (
    history["permit_number"].astype("string")
)

history["filed_dt"] = pd.to_datetime(
    history["filed_date"],
    errors="coerce"
)

history["filed_year_model"] = (
    history["filed_dt"].dt.year
)

history["days_to_issue"] = pd.to_numeric(
    history["days_to_issue"],
    errors="coerce"
)

history = history[
    (history["permit_category"] != "Over-the-counter")
    & history["filed_dt"].notna()
    & history["days_to_issue"].notna()
    & (history["days_to_issue"] >= 0)
].copy()

# Only use 2005-2019 history to build the baseline.
# This prevents validation-period information from leaking.
training_history = history[
    history["filed_year_model"] <= 2019
].copy()

category_stats = (
    training_history
    .groupby("permit_category")["days_to_issue"]
    .agg(
        category_p50=lambda x: x.quantile(0.50),
        category_p90=lambda x: x.quantile(0.90)
    )
)

global_p50 = training_history["days_to_issue"].quantile(0.50)
global_p90 = training_history["days_to_issue"].quantile(0.90)

print(
    f"Training-history rows for baseline: "
    f"{len(training_history):,}"
)

print("\nHistorical category values:")
print(category_stats)


# Keep one copy of each validation permit for the baseline.
baseline = (
    model_predictions
    .drop_duplicates(subset=["permit_number"])
    .copy()
)

baseline["p50"] = baseline[
    "permit_category"
].map(
    category_stats["category_p50"]
).fillna(global_p50)

baseline["p90"] = baseline[
    "permit_category"
].map(
    category_stats["category_p90"]
).fillna(global_p90)

baseline["model"] = "HistoricalCategoryRange"


all_predictions = pd.concat(
    [
        model_predictions,
        baseline,
    ],
    ignore_index=True
)

print(
    f"\nTotal rows including baseline: "
    f"{len(all_predictions):,}"
)

results = calculate_metrics(
    all_predictions
)

results = results.sort_values(
    [
        "permit_category",
        "model",
    ]
)

print("\nCategory-wise validation results:")
print(
    results.to_string(
        index=False,
        float_format=lambda value: f"{value:.2f}"
    )
)

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

results.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    f"\nSaved results to:\n{OUTPUT_FILE}"
)