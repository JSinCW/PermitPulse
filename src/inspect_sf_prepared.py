import pandas as pd

file_path = r"C:\Users\Harpa\Downloads\CP\data\processed\sf_permits_prepared.csv"

columns = [
    "Permit Number",
    "Permit Type Definition",
    "Current Status",
    "Filed Date",
    "Issued Date",
    "days_to_issue",
    "date_quality"
]

df = pd.read_csv(
    file_path,
    usecols=columns,
    low_memory=False
)

print("Rows and columns:", df.shape)

print("\nDate-quality categories:")
print(df["date_quality"].value_counts())

print("\nProcessing-time statistics:")
print(
    df["days_to_issue"].describe(
        percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
    )
)

negative_rows = df[df["days_to_issue"] < 0]

print("\nNegative-duration rows:", len(negative_rows))

print("\nExamples of negative-duration rows:")
print(
    negative_rows[
        [
            "Permit Number",
            "Filed Date",
            "Issued Date",
            "days_to_issue"
        ]
    ].head()
)

# Date coverage
date_columns = [
    column
    for column in [
        "Filed Date",
        "Issued Date",
        "Completed Date"
    ]
    if column in df.columns
]

for column in date_columns:
    parsed_dates = pd.to_datetime(
        df[column],
        format="mixed",
        errors="coerce"
    )

    print(f"\n{column} coverage:")
    print("Earliest:", parsed_dates.min())
    print("Latest:", parsed_dates.max())

if "Filed Date" in df.columns:
    filed_dates = pd.to_datetime(
        df["Filed Date"],
        format="mixed",
        errors="coerce"
    )

    year_counts = (
    filed_dates
    .dt.year
    .value_counts()
    .sort_index()
)

print("\nAll permits by filed year:")
print(year_counts.to_string())

print("\nYears with at least 100 permits:")
print(
    year_counts[
        year_counts >= 100
    ].to_string()
)