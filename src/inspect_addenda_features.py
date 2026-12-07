from pathlib import Path
import pandas as pd

input_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\sf_addenda_features.csv"
)

df = pd.read_csv(input_path, low_memory=False)

date_columns = [
    "first_arrive",
    "first_start",
    "last_finish",
    "last_approved"
]

for column in date_columns:
    df[column] = pd.to_datetime(
        df[column],
        format="mixed",
        errors="coerce"
    )

df["review_duration_days"] = pd.to_numeric(
    df["review_duration_days"],
    errors="coerce"
)

print("Rows and columns:", df.shape)

print("\nColumn names:")
print(list(df.columns))

print("\nMissing-value percentages:")
print(
    (df.isna().mean() * 100)
    .sort_values(ascending=False)
    .head(15)
)

print("\nDate coverage:")

for column in date_columns:
    print(
        column,
        "earliest:", df[column].min(),
        "latest:", df[column].max()
    )

print("\nReview-duration statistics:")
print(
    df["review_duration_days"]
    .describe(
        percentiles=[
            0.50,
            0.75,
            0.90,
            0.95,
            0.99
        ]
    )
)

print("\nApplications with review duration greater than one year:")
print(
    (df["review_duration_days"] > 365).sum()
)

print("\nTop 10 longest review durations:")
print(
    df[
        [
            "application_number",
            "review_record_count",
            "unique_review_steps",
            "unique_departments",
            "first_arrive",
            "last_finish",
            "review_duration_days"
        ]
    ]
    .sort_values(
        "review_duration_days",
        ascending=False
    )
    .head(10)
)

period_mask = (
    (df["first_arrive"] >= "2005-01-01")
    & (df["first_arrive"] < "2025-01-01")
)

print("\nApplications with first review date from 2005 through 2024:")
print(period_mask.sum())

print("\nApplications by first-review year:")
print(
    df.loc[period_mask, "first_arrive"]
    .dt.year
    .value_counts()
    .sort_index()
)