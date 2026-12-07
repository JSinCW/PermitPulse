import os
import numpy as np
import pandas as pd


INPUT_FILE = (
    "data/processed/sf_modeling_workload.csv"
)

OUTPUT_FILE = (
    "data/processed/otc_calibrated_test_predictions.csv"
)


def calculate_metrics(actual, p50, p90):
    upper = np.maximum(p90, p50)

    error = actual - upper

    pinball = np.mean(
        np.maximum(
            0.90 * error,
            -0.10 * error
        )
    )

    return {
        "p50_mae": np.mean(np.abs(actual - p50)),
        "p90_coverage_pct": np.mean(
            actual <= upper
        ) * 100,
        "p90_pinball_loss": pinball,
        "median_range_width": np.median(
            upper - p50
        ),
        "mean_range_width": np.mean(
            upper - p50
        ),
    }


print("Loading workload data...")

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

training = df[
    df["filed_year_model"] <= 2019
].copy()

validation = df[
    df["filed_year_model"].between(2020, 2021)
].copy()

test = df[
    df["filed_year_model"].between(2022, 2024)
].copy()

print(f"Training OTC rows: {len(training):,}")
print(f"Validation OTC rows: {len(validation):,}")
print(f"Test OTC rows: {len(test):,}")


# Training-only historical estimates
p50 = training["days_to_issue"].quantile(0.50)
p90 = training["days_to_issue"].quantile(0.90)

print(f"\nOriginal OTC P50: {p50:.2f} days")
print(f"Original OTC P90: {p90:.2f} days")


# Calibrate the upper bound using validation only
validation_residuals = (
    validation["days_to_issue"] - p90
)

adjustment = max(
    0,
    np.quantile(validation_residuals, 0.90)
)

calibrated_p90 = p90 + adjustment

print(
    f"Calibration adjustment: "
    f"{adjustment:.2f} days"
)

print(
    f"Calibrated OTC P90: "
    f"{calibrated_p90:.2f} days"
)


# Validation results
validation_actual = (
    validation["days_to_issue"].to_numpy()
)

validation_p50 = np.full(
    len(validation),
    p50
)

validation_original_p90 = np.full(
    len(validation),
    p90
)

validation_calibrated_p90 = np.full(
    len(validation),
    calibrated_p90
)

print("\nValidation - Original OTC Range")
print(
    calculate_metrics(
        validation_actual,
        validation_p50,
        validation_original_p90
    )
)

print("\nValidation - Calibrated OTC Range")
print(
    calculate_metrics(
        validation_actual,
        validation_p50,
        validation_calibrated_p90
    )
)


# Test results
test_actual = (
    test["days_to_issue"].to_numpy()
)

test_p50 = np.full(
    len(test),
    p50
)

test_original_p90 = np.full(
    len(test),
    p90
)

test_calibrated_p90 = np.full(
    len(test),
    calibrated_p90
)

print("\nTest - Original OTC Range")
print(
    calculate_metrics(
        test_actual,
        test_p50,
        test_original_p90
    )
)

print("\nTest - Calibrated OTC Range")
print(
    calculate_metrics(
        test_actual,
        test_p50,
        test_calibrated_p90
    )
)


output = test[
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

output["p50_days"] = test_p50
output["original_p90_days"] = test_original_p90
output["calibrated_p90_days"] = test_calibrated_p90
output["calibrated_range_width_days"] = (
    output["calibrated_p90_days"]
    - output["p50_days"]
)

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

output.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    f"\nSaved calibrated OTC predictions to:\n"
    f"{OUTPUT_FILE}"
)