import os
import pandas as pd

input_path = r"C:\Users\Harpa\Downloads\CP\data\raw\san_francisco_building_permits.csv"
output_path = r"C:\Users\Harpa\Downloads\CP\data\processed\sf_permits_prepared.csv"

os.makedirs(os.path.dirname(output_path), exist_ok=True)

first_chunk = True
total_rows = 0
valid_rows = 0
negative_rows = 0
missing_filed = 0
missing_issued = 0

for chunk in pd.read_csv(
    input_path,
    chunksize=100_000,
    low_memory=False
):
    filed_date = pd.to_datetime(
        chunk["Filed Date"],
        format="mixed",
        errors="coerce"
    )

    issued_date = pd.to_datetime(
        chunk["Issued Date"],
        format="mixed",
        errors="coerce"
    )

    chunk["days_to_issue"] = (
        issued_date - filed_date
    ).dt.days

    chunk["date_quality"] = "valid"

    both_missing = filed_date.isna() & issued_date.isna()
    filed_missing = filed_date.isna() & issued_date.notna()
    issued_missing = filed_date.notna() & issued_date.isna()
    negative_duration = chunk["days_to_issue"] < 0

    chunk.loc[both_missing, "date_quality"] = "missing_both_dates"
    chunk.loc[filed_missing, "date_quality"] = "missing_filed_date"
    chunk.loc[issued_missing, "date_quality"] = "missing_issued_date"
    chunk.loc[negative_duration, "date_quality"] = "negative_duration"

    total_rows += len(chunk)
    valid_rows += (
        chunk["days_to_issue"].notna()
        & (chunk["days_to_issue"] >= 0)
    ).sum()
    negative_rows += negative_duration.sum()
    missing_filed += filed_date.isna().sum()
    missing_issued += issued_date.isna().sum()

    chunk.to_csv(
        output_path,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False
    )

    first_chunk = False

print(f"Total rows processed: {total_rows:,}")
print(f"Valid processing-time rows: {valid_rows:,}")
print(f"Negative-duration rows: {negative_rows:,}")
print(f"Missing filed dates: {missing_filed:,}")
print(f"Missing issued dates: {missing_issued:,}")
print(f"Saved to: {output_path}")