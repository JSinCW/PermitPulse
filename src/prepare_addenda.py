from pathlib import Path
import pandas as pd

input_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\raw\sf_permit_addenda_routing.csv"
)

output_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\sf_addenda_prepared.csv"
)

keep_columns = [
    "primary_key",
    "application_number",
    "addenda_number",
    "step",
    "station",
    "arrive",
    "assign_date",
    "start_date",
    "in_hold_date",
    "out_hold_date",
    "finish_date",
    "approved_date",
    "plan_checked_by",
    "hold_description",
    "addenda_status",
    "department",
    "review_results",
    "data_as_of",
    "data_loaded_at"
]

date_columns = [
    "arrive",
    "assign_date",
    "start_date",
    "in_hold_date",
    "out_hold_date",
    "finish_date",
    "approved_date"
]

minimum_valid_date = pd.Timestamp("1980-01-01")
maximum_valid_date = pd.Timestamp("2025-12-31")

chunksize = 100_000
first_chunk = True
total_rows = 0
invalid_date_counts = {
    column: 0
    for column in date_columns
}

for chunk in pd.read_csv(
    input_path,
    usecols=keep_columns,
    dtype={"application_number": "string"},
    chunksize=chunksize,
    low_memory=False
):
    total_rows += len(chunk)

    for column in date_columns:
        parsed_dates = pd.to_datetime(
            chunk[column],
            format="mixed",
            errors="coerce"
        )

        invalid_dates = (
            parsed_dates.notna()
            & (
                (parsed_dates < minimum_valid_date)
                | (parsed_dates > maximum_valid_date)
            )
        )

        invalid_date_counts[column] += int(invalid_dates.sum())

        parsed_dates.loc[invalid_dates] = pd.NaT
        chunk[column] = parsed_dates

    # Marks whether the review record involved a hold.
    chunk["has_hold"] = (
        chunk["in_hold_date"].notna()
        | chunk["out_hold_date"].notna()
    )

    chunk.to_csv(
        output_path,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False,
        date_format="%Y-%m-%d %H:%M:%S"
    )

    first_chunk = False

print("Total rows processed:", total_rows)
print("\nInvalid dates converted to missing values:")

for column, count in invalid_date_counts.items():
    print(f"{column}: {count}")

print("\nSaved cleaned file to:")
print(output_path)