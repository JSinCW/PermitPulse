import os
import pandas as pd

input_path = r"C:\Users\Harpa\Downloads\CP\data\processed\sf_inspections_prepared.csv"
output_path = r"C:\Users\Harpa\Downloads\CP\data\processed\fact_inspection_cloud.csv"

header = pd.read_csv(input_path, nrows=0, low_memory=False).columns.tolist()

required_columns = [
    "reference_number",
    "appointment_date",
    "request_date"
]

missing = [
    column for column in required_columns
    if column not in header
]

if missing:
    print("Missing required columns:")
    print(missing)
    raise SystemExit("Stop: required columns were not found.")

optional_columns = [
    "reference_number_type",
    "inspection_description",
    "result",
    "code",
    "scheduled_date",
    "rescheduled_date",
    "zip_code",
    "inspector_district",
    "analysis_neighborhood",
    "request_to_appointment_days"
]

columns_to_read = required_columns + [
    column for column in optional_columns
    if column in header
]

first_chunk = True
total_rows = 0

for chunk in pd.read_csv(
    input_path,
    usecols=columns_to_read,
    dtype={"reference_number": "string"},
    chunksize=100_000,
    low_memory=False
):
    output = pd.DataFrame(index=chunk.index)

    output["reference_number"] = chunk["reference_number"]

    for column in [
        "reference_number_type",
        "inspection_description",
        "result",
        "code",
        "zip_code",
        "inspector_district",
        "analysis_neighborhood"
    ]:
        if column in chunk.columns:
            output[column] = chunk[column]
        else:
            output[column] = pd.NA

    date_columns = [
        "request_date",
        "scheduled_date",
        "rescheduled_date",
        "appointment_date"
    ]

    parsed_dates = {}

    for column in date_columns:
        if column in chunk.columns:
            parsed_dates[column] = pd.to_datetime(
                chunk[column],
                format="mixed",
                errors="coerce"
            )
            output[column] = parsed_dates[column].dt.strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        else:
            parsed_dates[column] = pd.NaT
            output[column] = pd.NA

    if "request_to_appointment_days" in chunk.columns:
        output["request_to_appointment_days"] = pd.to_numeric(
            chunk["request_to_appointment_days"],
            errors="coerce"
        )
    else:
        output["request_to_appointment_days"] = (
            parsed_dates["appointment_date"]
            - parsed_dates["request_date"]
        ).dt.total_seconds() / 86400

    output.to_csv(
        output_path,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False,
        na_rep=""
    )

    total_rows += len(output)
    first_chunk = False

file_size_mb = os.path.getsize(output_path) / (1024 * 1024)

print(f"Rows written: {total_rows:,}")
print(f"Cloud-ready file: {output_path}")
print(f"File size: {file_size_mb:.2f} MB")