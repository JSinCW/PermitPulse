import os
import numpy as np
import pandas as pd


INPUT_FILE = (
    "data/processed/sf_modeling_workload.csv"
)

OUTPUT_FILE = (
    "data/processed/otc_bucket_summary.csv"
)


df = pd.read_csv(
    INPUT_FILE,
    low_memory=False
)

df["filed_dt"] = pd.to_datetime(
    df["filed_date"],
    errors="coerce"
)

df["filed_year"] = df["filed_dt"].dt.year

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


df["otc_bucket"] = pd.cut(
    df["days_to_issue"],
    bins=[-1, 0, 7, 30, np.inf],
    labels=[
        "Same day",
        "1-7 days",
        "8-30 days",
        "31+ days",
    ]
)


def summarize(data, period):
    counts = (
        data["otc_bucket"]
        .value_counts()
        .reindex(
            [
                "Same day",
                "1-7 days",
                "8-30 days",
                "31+ days",
            ],
            fill_value=0
        )
    )

    summary = pd.DataFrame({
        "period": period,
        "bucket": counts.index,
        "permits": counts.values,
    })

    summary["percentage"] = (
        summary["permits"]
        / len(data)
        * 100
    )

    return summary


results = []

results.append(
    summarize(df, "All OTC")
)

results.append(
    summarize(
        df[df["filed_year"] <= 2019],
        "Training 2005-2019"
    )
)

results.append(
    summarize(
        df[df["filed_year"].between(2020, 2021)],
        "Validation 2020-2021"
    )
)

results.append(
    summarize(
        df[df["filed_year"].between(2022, 2024)],
        "Test 2022-2024"
    )
)

summary = pd.concat(
    results,
    ignore_index=True
)

print("\nOTC processing buckets:")
print(
    summary.to_string(
        index=False,
        float_format=lambda value: f"{value:.2f}"
    )
)

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

summary.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    f"\nSaved bucket summary to:\n"
    f"{OUTPUT_FILE}"
)