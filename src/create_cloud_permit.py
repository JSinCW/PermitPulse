import os
import pandas as pd

input_path = r"C:\Users\Harpa\Downloads\CP\data\processed\sf_integrated_contacts_2005_2024.csv"
output_path = r"C:\Users\Harpa\Downloads\CP\data\processed\fact_permit_cloud.csv"

columns_to_keep = [
    "Permit Number",
    "Permit Type",
    "Permit Type Definition",
    "Permit Creation Date",
    "Application Submission Method",
    "ADU",
    "Estimated Cost",
    "Existing Use",
    "Proposed Use",
    "Number of Existing Stories",
    "Number of Proposed Stories",
    "Existing Units",
    "Proposed Units",
    "Plansets",
    "Supervisor District",
    "Neighborhoods - Analysis Boundaries",
    "Zipcode",
    "days_to_issue",
    "permit_category"
]

header = pd.read_csv(input_path, nrows=0, low_memory=False).columns.tolist()

missing_columns = [
    column for column in columns_to_keep
    if column not in header
]

if missing_columns:
    print("Missing columns:")
    print(missing_columns)
    raise SystemExit("Stop: required columns were not found.")

first_chunk = True
total_rows = 0

for chunk in pd.read_csv(
    input_path,
    usecols=columns_to_keep,
    dtype={"Permit Number": "string"},
    chunksize=100_000,
    low_memory=False
):
    chunk = chunk.rename(columns={
        "Permit Number": "permit_number",
        "Permit Type": "permit_type",
        "Permit Type Definition": "permit_type_definition",
        "Permit Creation Date": "permit_creation_date",
        "Application Submission Method": "submission_method",
        "Estimated Cost": "estimated_cost",
        "Existing Use": "existing_use",
        "Proposed Use": "proposed_use",
        "Number of Existing Stories": "existing_stories",
        "Number of Proposed Stories": "proposed_stories",
        "Existing Units": "existing_units",
        "Proposed Units": "proposed_units",
        "Plansets": "plansets",
        "Supervisor District": "supervisor_district",
        "Neighborhoods - Analysis Boundaries": "neighborhood",
        "Zipcode": "zipcode"
    })

    chunk.to_csv(
        output_path,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False
    )

    total_rows += len(chunk)
    first_chunk = False

file_size_mb = os.path.getsize(output_path) / (1024 * 1024)

print(f"Rows written: {total_rows:,}")
print(f"Cloud-ready file: {output_path}")
print(f"File size: {file_size_mb:.2f} MB")