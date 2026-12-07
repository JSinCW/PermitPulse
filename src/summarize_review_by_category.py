import pandas as pd
from pathlib import Path


review_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\sf_review_metrics_prepared.csv"
)

permit_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\raw\san_francisco_building_permits.csv"
)

output_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\review_ranges_by_category.csv"
)


print("Loading review metrics...")

reviews = pd.read_csv(
    review_path,
    low_memory=False
)


print("Loading raw SF permits...")

permits = pd.read_csv(
    permit_path,
    usecols=[
        "Permit Number",
        "Permit Type Definition"
    ],
    dtype={
        "Permit Number": "string"
    },
    low_memory=False
)


# -----------------------------
# Create permit categories
# -----------------------------

permits["bpa"] = (
    permits["Permit Number"]
    .astype("string")
    .str.strip()
)

definition = (
    permits["Permit Type Definition"]
    .fillna("")
    .astype("string")
    .str.lower()
)

permits["permit_category"] = "Other"


# OTC receives priority
otc_mask = definition.str.contains(
    "otc",
    na=False
)

permits.loc[
    otc_mask,
    "permit_category"
] = "Over-the-counter"


mask = (
    permits["permit_category"].eq("Other")
    & definition.str.contains(
        "addition|alteration|repair",
        na=False
    )
)

permits.loc[
    mask,
    "permit_category"
] = "Alterations/repairs"


mask = (
    permits["permit_category"].eq("Other")
    & definition.str.contains(
        "new construction",
        na=False
    )
)

permits.loc[
    mask,
    "permit_category"
] = "New construction"


mask = (
    permits["permit_category"].eq("Other")
    & definition.str.contains(
        "demolition",
        na=False
    )
)

permits.loc[
    mask,
    "permit_category"
] = "Demolition"


mask = (
    permits["permit_category"].eq("Other")
    & definition.str.contains(
        "sign",
        na=False
    )
)

permits.loc[
    mask,
    "permit_category"
] = "Signs"


permit_categories = permits[
    ["bpa", "permit_category"]
].drop_duplicates(
    subset=["bpa"]
)


# -----------------------------
# Standardize review IDs
# -----------------------------

reviews["bpa"] = (
    reviews["bpa"]
    .astype("string")
    .str.strip()
)


# -----------------------------
# Keep core period and valid durations
# -----------------------------

reviews["calendar_days"] = pd.to_numeric(
    reviews["calendar_days"],
    errors="coerce"
)

reviews = reviews[
    (reviews["in_core_period"] == True)
    & reviews["calendar_days"].notna()
    & (reviews["calendar_days"] >= 0)
].copy()


# -----------------------------
# Convert SLA field
# -----------------------------

reviews["sla_met_numeric"] = (
    reviews["met_cal_sla"]
    .astype("string")
    .str.lower()
    .map({
        "true": 1,
        "false": 0
    })
)


# -----------------------------
# Join review records to categories
# -----------------------------

merged = reviews.merge(
    permit_categories,
    on="bpa",
    how="left"
)

print("\nReview records:", len(reviews))
print(
    "Matched permit categories:",
    merged["permit_category"].notna().sum()
)

print(
    "Category match percentage:",
    round(
        merged["permit_category"].notna().mean() * 100,
        2
    ),
    "%"
)

merged["permit_category"] = (
    merged["permit_category"]
    .fillna("Unknown")
)


# -----------------------------
# Create processing ranges
# -----------------------------

summary = (
    merged
    .groupby(
        [
            "permit_category",
            "review_type"
        ],
        dropna=False
    )
    .agg(
        review_records=(
            "bpa",
            "size"
        ),
        unique_applications=(
            "bpa",
            "nunique"
        ),
        median_days=(
            "calendar_days",
            "median"
        ),
        p75_days=(
            "calendar_days",
            lambda values: values.quantile(0.75)
        ),
        p90_days=(
            "calendar_days",
            lambda values: values.quantile(0.90)
        ),
        average_days=(
            "calendar_days",
            "mean"
        ),
        sla_met_pct=(
            "sla_met_numeric",
            "mean"
        )
    )
    .reset_index()
)


summary["sla_met_pct"] = (
    summary["sla_met_pct"] * 100
)

summary = summary.round(2)


# -----------------------------
# Save output
# -----------------------------

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

summary.to_csv(
    output_path,
    index=False
)


print("\nReview ranges by permit category and review type:")
print(summary)

print("\nSaved file:")
print(output_path)