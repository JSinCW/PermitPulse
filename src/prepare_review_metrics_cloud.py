import pandas as pd
from pathlib import Path


input_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\sf_review_metrics_prepared.csv"
)

output_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\fact_review_metrics_cloud.csv"
)


columns_to_keep = [
    "primary_key",
    "bpa",
    "addenda",
    "bpa_addenda",
    "permit_type",
    "filed_date",
    "status",
    "department",
    "station",
    "review_type",
    "review_number",
    "review_results",
    "arrive_date",
    "start_date",
    "sla_days",
    "due_date",
    "finish_date",
    "calendar_days",
    "met_cal_sla",
    "in_core_period",
    "review_completed",
    "review_status",
    "sla_status",
    "data_as_of",
    "data_loaded_at"
]


print("Loading prepared review metrics...")

df = pd.read_csv(
    input_path,
    low_memory=False
)


missing_columns = [
    column
    for column in columns_to_keep
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )


cloud_file = df[columns_to_keep].copy()

cloud_file = cloud_file.rename(
    columns={
        "bpa": "permit_number"
    }
)


# Remove duplicate review-event IDs
cloud_file = cloud_file.drop_duplicates(
    subset=["primary_key"]
)


# Format date columns consistently
date_columns = [
    "filed_date",
    "arrive_date",
    "start_date",
    "due_date",
    "finish_date",
    "data_as_of",
    "data_loaded_at"
]

for column in date_columns:
    cloud_file[column] = pd.to_datetime(
        cloud_file[column],
        errors="coerce"
    ).dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )


cloud_file.to_csv(
    output_path,
    index=False
)


file_size_mb = (
    output_path.stat().st_size
    / (1024 * 1024)
)

print("\nRows:", len(cloud_file))
print("Columns:", len(cloud_file.columns))
print(
    "Unique permits:",
    cloud_file["permit_number"].nunique()
)
print(
    f"File size: {file_size_mb:.2f} MB"
)

print("\nSaved cloud-ready file to:")
print(output_path)