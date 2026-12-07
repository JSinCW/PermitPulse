from pathlib import Path

import pandas as pd


input_path = Path(
    "data/processed/sf_modeling_one_row.csv"
)

output_path = Path(
    "data/processed/sf_modeling_workload.csv"
)


print("Loading one-row-per-permit data...")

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

# Keep the same modeling period and valid targets
df = df[
    df["filed_year"].between(2005, 2024)
    & df["days_to_issue"].notna()
    & (df["days_to_issue"] >= 0)
].copy()

# Assign each permit to its filing month
df["filed_month_start"] = (
    df["filed_date"]
    .dt.to_period("M")
    .dt.to_timestamp()
)

print("Rows:", len(df))
print(
    "Unique permits:",
    df["permit_number"].nunique()
)

# Monthly category statistics
monthly = (
    df
    .groupby(
        [
            "permit_category",
            "filed_month_start",
        ],
        as_index=False
    )
    .agg(
        month_median_days=(
            "days_to_issue",
            "median"
        ),
        month_permit_volume=(
            "permit_number",
            "count"
        ),
    )
)

# Create a complete category-by-month calendar
all_months = pd.date_range(
    start=df["filed_month_start"].min(),
    end=df["filed_month_start"].max(),
    freq="MS"
)

categories = sorted(
    df["permit_category"]
    .dropna()
    .unique()
)

complete_index = pd.MultiIndex.from_product(
    [
        categories,
        all_months,
    ],
    names=[
        "permit_category",
        "filed_month_start",
    ]
)

monthly = (
    monthly
    .set_index(
        [
            "permit_category",
            "filed_month_start",
        ]
    )
    .reindex(complete_index)
    .reset_index()
)

# Months with no permits should have zero volume
monthly["month_permit_volume"] = (
    monthly["month_permit_volume"]
    .fillna(0)
)

# Calculate historical features using only previous months
history_parts = []

for category, group in monthly.groupby(
    "permit_category"
):
    group = group.sort_values(
        "filed_month_start"
    ).copy()

    previous_month_median = (
        group["month_median_days"]
        .shift(1)
    )

    previous_month_volume = (
        group["month_permit_volume"]
        .shift(1)
    )

    group["prior_3m_category_median"] = (
        previous_month_median
        .rolling(
            window=3,
            min_periods=1
        )
        .median()
    )

    group["prior_12m_category_median"] = (
        previous_month_median
        .rolling(
            window=12,
            min_periods=1
        )
        .median()
    )

    group["prior_3m_permit_volume"] = (
        previous_month_volume
        .rolling(
            window=3,
            min_periods=1
        )
        .sum()
    )

    group["prior_12m_permit_volume"] = (
        previous_month_volume
        .rolling(
            window=12,
            min_periods=1
        )
        .sum()
    )

    history_parts.append(group)

monthly_with_history = pd.concat(
    history_parts,
    ignore_index=True
)

workload_features = [
    "permit_category",
    "filed_month_start",
    "prior_3m_category_median",
    "prior_12m_category_median",
    "prior_3m_permit_volume",
    "prior_12m_permit_volume",
]

df = df.merge(
    monthly_with_history[workload_features],
    on=[
        "permit_category",
        "filed_month_start",
    ],
    how="left",
    validate="many_to_one"
)

# Remove helper month column
df.drop(
    columns=["filed_month_start"],
    inplace=True
)

# Confirm the modeling grain
duplicate_count = (
    df["permit_number"]
    .duplicated()
    .sum()
)

if duplicate_count > 0:
    raise ValueError(
        f"Duplicate permits remain: {duplicate_count}"
    )

print("\nWorkload features created.")

print("\nMissing workload-feature percentages:")
print(
    df[
        [
            "prior_3m_category_median",
            "prior_12m_category_median",
            "prior_3m_permit_volume",
            "prior_12m_permit_volume",
        ]
    ]
    .isna()
    .mean()
    .mul(100)
    .round(2)
)

print("\nSample workload features:")
print(
    df[
        [
            "permit_category",
            "filed_date",
            "prior_3m_category_median",
            "prior_12m_category_median",
            "prior_3m_permit_volume",
            "prior_12m_permit_volume",
        ]
    ]
    .head(10)
)

df.to_csv(
    output_path,
    index=False
)

print("\nSaved workload-feature file to:")
print(output_path)