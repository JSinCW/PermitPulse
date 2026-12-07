from pathlib import Path
import pandas as pd

project_dir = Path(__file__).resolve().parents[1]

file_path = (
    project_dir
    / "data"
    / "raw"
    / "sf_building_inspections.csv"
)

print("Loading inspection data...")

# Read a small sample first
sample = pd.read_csv(
    file_path,
    nrows=5,
    low_memory=False
)

columns = sample.columns.tolist()

print("Column names:")
print(columns)

print("\nFirst five rows:")
print(sample)

# Identify possible date/time columns
date_columns = [
    column for column in columns
    if "date" in column.lower()
    or "time" in column.lower()
]

total_rows = 0
missing_counts = pd.Series(
    0,
    index=columns,
    dtype="int64"
)

date_min = {}
date_max = {}

print("\nScanning all inspection rows...")

for chunk in pd.read_csv(
    file_path,
    chunksize=100_000,
    low_memory=False
):
    total_rows += len(chunk)

    missing_counts = missing_counts.add(
        chunk.isna().sum(),
        fill_value=0
    )

    for column in date_columns:
        parsed_dates = pd.to_datetime(
            chunk[column],
            errors="coerce"
        )

        if parsed_dates.notna().any():
            current_min = parsed_dates.min()
            current_max = parsed_dates.max()

            if column not in date_min or current_min < date_min[column]:
                date_min[column] = current_min

            if column not in date_max or current_max > date_max[column]:
                date_max[column] = current_max

print(f"\nRows: {total_rows:,}")
print(f"Columns: {len(columns)}")

print("\nMissing values:")
missing_percentages = (
    missing_counts / total_rows * 100
).sort_values(ascending=False)

print(
    pd.DataFrame({
        "missing_count": missing_counts,
        "missing_percentage": missing_percentages.round(2)
    }).sort_values(
        "missing_percentage",
        ascending=False
    )
)

print("\nPossible date/time columns:")
print(date_columns)

print("\nDate coverage:")

for column in date_columns:
    print(
        f"{column}: "
        f"{date_min.get(column)} "
        f"to "
        f"{date_max.get(column)}"
    )