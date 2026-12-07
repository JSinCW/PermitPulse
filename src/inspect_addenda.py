from pathlib import Path
import pandas as pd

input_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\raw\sf_permit_addenda_routing.csv"
)

chunksize = 100_000
total_rows = 0
first_chunk = None
missing_counts = None
date_columns = []
date_min = {}
date_max = {}

for chunk in pd.read_csv(
    input_path,
    chunksize=chunksize,
    low_memory=False
):
    if first_chunk is None:
        first_chunk = chunk.copy()
        missing_counts = pd.Series(
            0,
            index=chunk.columns,
            dtype="int64"
        )

        date_columns = [
            column
            for column in chunk.columns
            if "date" in column.lower()
            or "time" in column.lower()
        ]

    total_rows += len(chunk)
    missing_counts += chunk.isna().sum()

    for column in date_columns:
        parsed_dates = pd.to_datetime(
            chunk[column],
            format="mixed",
            errors="coerce"
        )

        if parsed_dates.notna().any():
            current_min = parsed_dates.min()
            current_max = parsed_dates.max()

            if column not in date_min or current_min < date_min[column]:
                date_min[column] = current_min

            if column not in date_max or current_max > date_max[column]:
                date_max[column] = current_max


print("Rows:", total_rows)
print("Columns:", len(first_chunk.columns))

print("\nColumn names:")
print(list(first_chunk.columns))

print("\nFirst five rows:")
print(first_chunk.head())

print("\nMost missing values:")
print(
    (missing_counts / total_rows * 100)
    .sort_values(ascending=False)
    .head(20)
)

print("\nDate/time columns:")
print(date_columns)

print("\nDate coverage:")
for column in date_columns:
    print(
        column,
        "earliest:", date_min.get(column),
        "latest:", date_max.get(column)
    )