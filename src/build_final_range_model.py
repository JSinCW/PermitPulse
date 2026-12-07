import os
import numpy as np
import pandas as pd


WORKLOAD_FILE = (
    "data/processed/sf_modeling_workload.csv"
)

LGBM_FILE = (
    "data/processed/lgbm_processing_ranges_test.csv"
)

HGB_FILE = (
    "data/processed/sklearn_histgb_ranges_test.csv"
)

SIGNS_FILE = (
    "data/processed/signs_calibrated_test_predictions.csv"
)

OUTPUT_FILE = (
    "data/processed/final_range_predictions_test.csv"
)

METRICS_FILE = (
    "data/processed/final_range_metrics_test.csv"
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


def load_prediction_file(
    file_path,
    model_name,
    p50_candidates,
    p90_candidates
):
    print(f"Loading {model_name} predictions...")

    df = pd.read_csv(file_path)

    actual_column = find_column(
        df.columns,
        [
            "actual_days",
            "actual",
            "days_to_issue",
            "actual_processing_days",
        ],
        "actual"
    )

    p50_column = find_column(
        df.columns,
        p50_candidates,
        "p50"
    )

    p90_column = find_column(
        df.columns,
        p90_candidates,
        "p90"
    )

    required_columns = [
        "permit_number",
        "permit_category",
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column '{column}' "
                f"in {file_path}"
            )

    result = df[
        [
            "permit_number",
            "permit_category",
        ]
    ].copy()

    result["permit_number"] = (
        result["permit_number"].astype("string")
    )

    result["actual_days"] = pd.to_numeric(
        df[actual_column],
        errors="coerce"
    )

    result["p50_days"] = pd.to_numeric(
        df[p50_column],
        errors="coerce"
    )

    result["p90_days"] = pd.to_numeric(
        df[p90_column],
        errors="coerce"
    )

    result["model"] = model_name

    result = result.dropna(
        subset=[
            "permit_number",
            "permit_category",
            "actual_days",
            "p50_days",
            "p90_days",
        ]
    )

    print(f"Rows loaded: {len(result):,}")
    print(f"Actual column used: {actual_column}")
    print(f"P50 column used: {p50_column}")
    print(f"P90 column used: {p90_column}")

    return result


def pinball_loss(actual, upper_bound, quantile=0.90):
    error = actual - upper_bound

    return np.mean(
        np.maximum(
            quantile * error,
            (quantile - 1) * error
        )
    )


def calculate_metrics(data):
    actual = data["actual_days"].to_numpy()
    p50 = data["p50_days"].to_numpy()
    p90 = np.maximum(
        data["p90_days"].to_numpy(),
        p50
    )

    return {
        "rows": len(data),
        "p50_mae": np.mean(
            np.abs(actual - p50)
        ),
        "p90_coverage_pct": np.mean(
            actual <= p90
        ) * 100,
        "p90_pinball_loss": pinball_loss(
            actual,
            p90
        ),
        "median_range_width": np.median(
            p90 - p50
        ),
        "mean_range_width": np.mean(
            p90 - p50
        ),
    }


print("Loading model prediction files...")

lgbm = load_prediction_file(
    LGBM_FILE,
    "LightGBM",
    [
        "predicted_p50",
        "lgbm_p50_days",
        "lightgbm_p50_days",
        "p50_prediction",
        "p50_days",
    ],
    [
        "predicted_p90",
        "lgbm_p90_days",
        "lightgbm_p90_days",
        "p90_prediction",
        "p90_days",
    ]
)

hgb = load_prediction_file(
    HGB_FILE,
    "HistGradientBoosting",
    [
        "sklearn_p50_days",
        "histgb_p50_days",
        "p50_prediction",
        "p50_days",
    ],
    [
        "sklearn_p90_days",
        "histgb_p90_days",
        "p90_prediction",
        "p90_days",
    ]
)

signs = load_prediction_file(
    SIGNS_FILE,
    "CalibratedSignsRange",
    [
        "p50_days",
        "sklearn_p50_days",
        "predicted_p50",
    ],
    [
        "calibrated_p90_days",
        "p90_days",
        "sklearn_p90_days",
        "predicted_p90",
    ]
)


print("\nBuilding final non-OTC predictions...")

# Start with LightGBM for all non-OTC permits.
final_non_otc = lgbm[
    [
        "permit_number",
        "permit_category",
        "actual_days",
        "p50_days",
        "p90_days",
    ]
].copy()

final_non_otc["method"] = "LightGBM"


# Use HistGradientBoosting for alterations/repairs.
hgb_lookup = hgb.set_index("permit_number")

alteration_mask = (
    final_non_otc["permit_category"]
    == "Alterations/repairs"
)

alteration_ids = final_non_otc.loc[
    alteration_mask,
    "permit_number"
]

final_non_otc.loc[
    alteration_mask,
    "p50_days"
] = alteration_ids.map(
    hgb_lookup["p50_days"]
).to_numpy()

final_non_otc.loc[
    alteration_mask,
    "p90_days"
] = alteration_ids.map(
    hgb_lookup["p90_days"]
).to_numpy()

final_non_otc.loc[
    alteration_mask,
    "method"
] = "HistGradientBoosting"


# Use the calibrated range for Signs.
signs_lookup = signs.set_index("permit_number")

sign_mask = (
    final_non_otc["permit_category"]
    == "Signs"
)

sign_ids = final_non_otc.loc[
    sign_mask,
    "permit_number"
]

final_non_otc.loc[
    sign_mask,
    "p50_days"
] = sign_ids.map(
    signs_lookup["p50_days"]
).to_numpy()

final_non_otc.loc[
    sign_mask,
    "p90_days"
] = sign_ids.map(
    signs_lookup["p90_days"]
).to_numpy()

final_non_otc.loc[
    sign_mask,
    "method"
] = "CalibratedSignsRange"


final_non_otc["p90_days"] = np.maximum(
    final_non_otc["p90_days"],
    final_non_otc["p50_days"]
)

final_non_otc["range_width_days"] = (
    final_non_otc["p90_days"]
    - final_non_otc["p50_days"]
)

print(
    f"Non-OTC final rows: "
    f"{len(final_non_otc):,}"
)


print("\nAdding OTC historical range...")

workload = pd.read_csv(
    WORKLOAD_FILE,
    low_memory=False
)

workload["permit_number"] = (
    workload["permit_number"].astype("string")
)

workload["filed_dt"] = pd.to_datetime(
    workload["filed_date"],
    errors="coerce"
)

workload["filed_year_model"] = (
    workload["filed_dt"].dt.year
)

workload["days_to_issue"] = pd.to_numeric(
    workload["days_to_issue"],
    errors="coerce"
)

workload = workload[
    workload["filed_dt"].notna()
    & workload["days_to_issue"].notna()
    & (workload["days_to_issue"] >= 0)
].copy()

training_history = workload[
    workload["filed_year_model"] <= 2019
].copy()

test_history = workload[
    workload["filed_year_model"].between(2022, 2024)
].copy()

otc_training = training_history[
    training_history["permit_category"]
    == "Over-the-counter"
]

otc_test = test_history[
    test_history["permit_category"]
    == "Over-the-counter"
].copy()

otc_p50 = otc_training[
    "days_to_issue"
].quantile(0.50)

otc_p90 = otc_training[
    "days_to_issue"
].quantile(0.90)

print(f"OTC training rows: {len(otc_training):,}")
print(f"OTC test rows: {len(otc_test):,}")
print(f"OTC historical P50: {otc_p50:.2f} days")
print(f"OTC historical P90: {otc_p90:.2f} days")

otc_predictions = otc_test[
    [
        "permit_number",
        "permit_category",
        "days_to_issue",
    ]
].copy()

otc_predictions = otc_predictions.rename(
    columns={
        "days_to_issue": "actual_days"
    }
)

otc_predictions["p50_days"] = otc_p50
otc_predictions["p90_days"] = otc_p90
otc_predictions["method"] = (
    "OTCHistoricalRange"
)

otc_predictions["range_width_days"] = (
    otc_predictions["p90_days"]
    - otc_predictions["p50_days"]
)


final_predictions = pd.concat(
    [
        final_non_otc,
        otc_predictions,
    ],
    ignore_index=True
)

final_predictions["p90_days"] = np.maximum(
    final_predictions["p90_days"],
    final_predictions["p50_days"]
)

final_predictions["range_width_days"] = (
    final_predictions["p90_days"]
    - final_predictions["p50_days"]
)

final_predictions = final_predictions[
    [
        "permit_number",
        "permit_category",
        "actual_days",
        "p50_days",
        "p90_days",
        "range_width_days",
        "method",
    ]
].copy()


print(
    f"\nFinal all-category rows: "
    f"{len(final_predictions):,}"
)

print("\nRows by selected method:")
print(
    final_predictions["method"].value_counts()
)


print("\nFinal overall test metrics:")

overall_metrics = calculate_metrics(
    final_predictions
)

for key, value in overall_metrics.items():
    print(f"{key}: {value:.2f}")


print("\nFinal metrics by category:")

category_results = []

for category, group in final_predictions.groupby(
    "permit_category"
):
    metrics = calculate_metrics(group)
    metrics["permit_category"] = category
    metrics["method"] = group["method"].iloc[0]
    category_results.append(metrics)

category_results = pd.DataFrame(
    category_results
)

category_results = category_results[
    [
        "permit_category",
        "method",
        "rows",
        "p50_mae",
        "p90_coverage_pct",
        "p90_pinball_loss",
        "median_range_width",
        "mean_range_width",
    ]
]

print(
    category_results.to_string(
        index=False,
        float_format=lambda value: f"{value:.2f}"
    )
)


os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

final_predictions.to_csv(
    OUTPUT_FILE,
    index=False
)

category_results.to_csv(
    METRICS_FILE,
    index=False
)

print(
    f"\nSaved final predictions to:\n"
    f"{OUTPUT_FILE}"
)

print(
    f"\nSaved final metrics to:\n"
    f"{METRICS_FILE}"
)