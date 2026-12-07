import os
import numpy as np
import pandas as pd
import joblib


VALIDATION_FILE = (
    "data/processed/sklearn_histgb_ranges_validation.csv"
)

TEST_FILE = (
    "data/processed/sklearn_histgb_ranges_test.csv"
)

OUTPUT_FILE = (
    "data/processed/signs_calibrated_test_predictions.csv"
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
        "p90_coverage_pct": np.mean(actual <= upper) * 100,
        "p90_pinball_loss": pinball,
        "median_range_width": np.median(upper - p50),
        "mean_range_width": np.mean(upper - p50),
    }


validation = pd.read_csv(VALIDATION_FILE)
test = pd.read_csv(TEST_FILE)

validation = validation[
    validation["permit_category"] == "Signs"
].copy()

test = test[
    test["permit_category"] == "Signs"
].copy()

print(f"Validation Signs rows: {len(validation):,}")
print(f"Test Signs rows: {len(test):,}")


# Calculate how much the validation P90 underestimated actual times.
validation_residuals = (
    validation["actual_days"]
    - validation["sklearn_p90_days"]
)

adjustment = max(
    0,
    np.quantile(validation_residuals, 0.90)
)

print(
    f"\nP90 calibration adjustment: "
    f"{adjustment:.2f} days"
)


# Validation performance before and after calibration
validation_actual = validation["actual_days"].to_numpy()
validation_p50 = validation["sklearn_p50_days"].to_numpy()
validation_p90 = validation["sklearn_p90_days"].to_numpy()

validation_calibrated_p90 = np.maximum(
    validation_p90 + adjustment,
    validation_p50
)

print("\nValidation - Original Signs Range")
print(
    calculate_metrics(
        validation_actual,
        validation_p50,
        validation_p90
    )
)

print("\nValidation - Calibrated Signs Range")
print(
    calculate_metrics(
        validation_actual,
        validation_p50,
        validation_calibrated_p90
    )
)


# Apply the validation adjustment to untouched test data
test_actual = test["actual_days"].to_numpy()
test_p50 = test["sklearn_p50_days"].to_numpy()
test_p90 = test["sklearn_p90_days"].to_numpy()

test_calibrated_p90 = np.maximum(
    test_p90 + adjustment,
    test_p50
)

print("\nTest - Original Signs Range")
print(
    calculate_metrics(
        test_actual,
        test_p50,
        test_p90
    )
)

print("\nTest - Calibrated Signs Range")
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
        "actual_days",
    ]
].copy()

output["p50_days"] = test_p50
output["original_p90_days"] = test_p90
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
    f"\nSaved calibrated Signs predictions to:\n"
    f"{OUTPUT_FILE}"
)

joblib.dump(
    {
        "p90_adjustment_days": 58.04
    },
    "data/models/signs_calibration_bundle.joblib"
)

print(
    "Saved Signs calibration bundle to:\n"
    "data/models/signs_calibration_bundle.joblib"
)