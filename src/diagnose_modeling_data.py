from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression


input_path = Path(
    "data/processed/sf_modeling_one_row.csv"
)


print("Loading corrected modeling data...")

df = pd.read_csv(
    input_path,
    low_memory=False
)

df.columns = [
    column.strip().lower().replace(" ", "_")
    for column in df.columns
]

df["permit_number"] = (
    df["permit_number"]
    .astype("string")
    .str.strip()
)

df["days_to_issue"] = pd.to_numeric(
    df["days_to_issue"],
    errors="coerce"
)

df["filed_date"] = pd.to_datetime(
    df["filed_date"],
    format="mixed",
    errors="coerce"
)

df["filed_year"] = df["filed_date"].dt.year

# Keep valid records in the core period
df = df[
    df["filed_year"].between(2005, 2024)
    & df["days_to_issue"].notna()
    & (df["days_to_issue"] >= 0)
].copy()

print("\nRows:", len(df))
print(
    "Unique permits:",
    df["permit_number"].nunique()
)
print(
    "Duplicate permits:",
    df["permit_number"].duplicated().sum()
)

# --------------------------------------------------
# 1. Target distribution
# --------------------------------------------------

target = df["days_to_issue"]

print("\nTarget distribution:")
print(f"Mean: {target.mean():.2f}")
print(f"Median: {target.median():.2f}")
print(f"Standard deviation: {target.std():.2f}")
print(f"Skewness: {target.skew():.2f}")
print(f"P90: {target.quantile(0.90):.2f}")
print(f"P95: {target.quantile(0.95):.2f}")
print(f"Maximum: {target.max():.2f}")

print("\nTarget percentiles:")
print(target.describe(percentiles=[
    0.50,
    0.75,
    0.90,
    0.95,
    0.99
]))

# --------------------------------------------------
# 2. Permit-category analysis
# --------------------------------------------------

category_summary = (
    df
    .groupby("permit_category")
    .agg(
        permits=("permit_number", "count"),
        mean_days=("days_to_issue", "mean"),
        median_days=("days_to_issue", "median"),
        p90_days=(
            "days_to_issue",
            lambda values: values.quantile(0.90)
        ),
        p95_days=(
            "days_to_issue",
            lambda values: values.quantile(0.95)
        ),
    )
    .round(2)
    .sort_values("permits", ascending=False)
)

print("\nProcessing time by category:")
print(category_summary)

# --------------------------------------------------
# 3. Pandemic-period analysis
# --------------------------------------------------

df["period"] = pd.cut(
    df["filed_year"],
    bins=[2004, 2019, 2021, 2024],
    labels=[
        "Pre-pandemic: 2005-2019",
        "Pandemic: 2020-2021",
        "Recent: 2022-2024"
    ]
)

period_summary = (
    df
    .groupby("period", observed=True)
    .agg(
        permits=("permit_number", "count"),
        mean_days=("days_to_issue", "mean"),
        median_days=("days_to_issue", "median"),
        p90_days=(
            "days_to_issue",
            lambda values: values.quantile(0.90)
        ),
        p95_days=(
            "days_to_issue",
            lambda values: values.quantile(0.95)
        ),
    )
    .round(2)
)

print("\nProcessing time by period:")
print(period_summary)

# --------------------------------------------------
# 4. Missing-value analysis
# --------------------------------------------------

features_to_check = [
    "estimated_cost",
    "revised_cost",
    "number_of_existing_stories",
    "number_of_proposed_stories",
    "existing_units",
    "proposed_units",
    "plansets",
    "existing_use",
    "proposed_use",
    "application_submission_method",
    "neighborhoods_-_analysis_boundaries",
    "zipcode",
    "description",
]

available_features = [
    column
    for column in features_to_check
    if column in df.columns
]

missing_summary = (
    df[available_features]
    .isna()
    .mean()
    .mul(100)
    .round(2)
    .sort_values(ascending=False)
)

print("\nMissing-value percentages:")
print(missing_summary)

# --------------------------------------------------
# 5. Numeric correlations and multicollinearity
# --------------------------------------------------

numeric_candidates = [
    "estimated_cost",
    "revised_cost",
    "number_of_existing_stories",
    "number_of_proposed_stories",
    "existing_units",
    "proposed_units",
    "plansets",
    "description_length",
    "description_word_count",
]

numeric_features = [
    column
    for column in numeric_candidates
    if column in df.columns
]

numeric_data = df[numeric_features].apply(
    pd.to_numeric,
    errors="coerce"
)

imputer = SimpleImputer(strategy="median")

numeric_imputed = pd.DataFrame(
    imputer.fit_transform(numeric_data),
    columns=numeric_features
)

correlation_matrix = numeric_imputed.corr()

high_correlations = []

for i, first_column in enumerate(numeric_features):
    for second_column in numeric_features[i + 1:]:
        correlation = correlation_matrix.loc[
            first_column,
            second_column
        ]

        if abs(correlation) >= 0.70:
            high_correlations.append({
                "feature_1": first_column,
                "feature_2": second_column,
                "correlation": round(correlation, 3)
            })

print("\nStrong numeric correlations:")
if high_correlations:
    print(pd.DataFrame(high_correlations))
else:
    print("No correlations above 0.70.")

# Calculate VIF
def calculate_vif(data):
    vif_results = []

    for index, column in enumerate(data.columns):
        y = data[column].values
        other_columns = data.drop(
            columns=[column]
        )

        if other_columns.shape[1] == 0:
            vif = 1.0
        else:
            model = LinearRegression()
            model.fit(other_columns, y)
            r_squared = model.score(
                other_columns,
                y
            )

            if r_squared >= 0.999999:
                vif = np.inf
            else:
                vif = 1 / (1 - r_squared)

        vif_results.append({
            "feature": column,
            "VIF": round(vif, 2)
        })

    return pd.DataFrame(vif_results)


print("\nVariance Inflation Factors:")
print(
    calculate_vif(numeric_imputed)
    .sort_values("VIF", ascending=False)
)

# --------------------------------------------------
# 6. Monthly time dependence
# --------------------------------------------------

df["filed_month"] = (
    df["filed_date"]
    .dt.to_period("M")
    .dt.to_timestamp()
)

monthly = (
    df
    .groupby("filed_month")
    .agg(
        permits=("permit_number", "count"),
        average_days=("days_to_issue", "mean"),
        median_days=("days_to_issue", "median"),
    )
    .sort_index()
)

print("\nMonthly processing-time autocorrelation:")

print(
    "Average processing-time lag-1 correlation:",
    round(
        monthly["average_days"].autocorr(lag=1),
        3
    )
)

print(
    "Median processing-time lag-1 correlation:",
    round(
        monthly["median_days"].autocorr(lag=1),
        3
    )
)

print("\nDiagnostics completed.")