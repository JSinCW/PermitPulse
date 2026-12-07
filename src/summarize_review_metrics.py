import pandas as pd
from pathlib import Path

input_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\sf_review_metrics_prepared.csv"
)

output_department = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\review_ranges_by_department.csv"
)

output_type = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\review_ranges_by_type.csv"
)

df = pd.read_csv(input_path, low_memory=False)

# Keep only the core project period
df = df[df["in_core_period"] == True].copy()

# Keep valid review-duration values
df["calendar_days"] = pd.to_numeric(
    df["calendar_days"],
    errors="coerce"
)

df = df[
    df["calendar_days"].notna()
    & (df["calendar_days"] >= 0)
].copy()

# Convert SLA field to numeric
df["sla_met_numeric"] = (
    df["met_cal_sla"]
    .astype("string")
    .str.lower()
    .map({
        "true": 1,
        "false": 0
    })
)

def summarize(group):
    return pd.Series({
        "review_records": len(group),
        "unique_applications": group["bpa"].nunique(),
        "median_days": group["calendar_days"].median(),
        "p75_days": group["calendar_days"].quantile(0.75),
        "p90_days": group["calendar_days"].quantile(0.90),
        "average_days": group["calendar_days"].mean(),
        "sla_records": group["sla_met_numeric"].notna().sum(),
        "sla_met_pct": group["sla_met_numeric"].mean() * 100
    })

by_department = (
    df.groupby("department")
    .apply(summarize, include_groups=False)
    .reset_index()
)

by_type = (
    df.groupby("review_type")
    .apply(summarize, include_groups=False)
    .reset_index()
)

by_department.to_csv(
    output_department,
    index=False
)

by_type.to_csv(
    output_type,
    index=False
)

print("Core-period review records:", len(df))

print("\nReview ranges by department:")
print(by_department.round(2))

print("\nReview ranges by review type:")
print(by_type.round(2))

print("\nSaved:")
print(output_department)
print(output_type)