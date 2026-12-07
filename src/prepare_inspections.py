from pathlib import Path
import pandas as pd

project_dir = Path(__file__).resolve().parents[1]

input_path = (
    project_dir
    / "data"
    / "raw"
    / "sf_building_inspections.csv"
)

output_path = (
    project_dir
    / "data"
    / "processed"
    / "sf_inspections_prepared.csv"
)

print("Loading inspection data...")

df = pd.read_csv(
    input_path,
    low_memory=False
)

print(f"Raw rows: {len(df):,}")

# Standardize text fields
df["reference_number"] = (
    df["reference_number"]
    .astype("string")
    .str.strip()
)

df["reference_number_type"] = (
    df["reference_number_type"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# Keep only inspections connected to permits.
# Complaint records are not part of the building-permit workflow.
df = df[
    df["reference_number_type"] == "permit"
].copy()

print(f"Rows after keeping permit inspections: {len(df):,}")

# Parse inspection-related dates
date_columns = [
    "scheduled_date",
    "rescheduled_date",
    "appointment_date",
    "request_date",
    "request_taken_date"
]

for column in date_columns:
    df[column] = pd.to_datetime(
        df[column],
        format="mixed",
        errors="coerce"
    )

# Use appointment_date as the main inspection-event date
df["inspection_date"] = df["appointment_date"]

# Keep the common historical analysis period
start_date = pd.Timestamp("2014-01-01")
end_date = pd.Timestamp("2024-12-31 23:59:59")

df = df[
    (df["inspection_date"] >= start_date)
    & (df["inspection_date"] <= end_date)
].copy()

print(
    f"Rows after keeping inspections from 2014 through 2024: "
    f"{len(df):,}"
)

# Create a synthetic event ID because the source does not provide
# a dedicated inspection-event identifier
df.insert(
    0,
    "inspection_id",
    range(1, len(df) + 1)
)

# Standardize useful text fields
text_columns = [
    "inspection_description",
    "result",
    "inspector",
    "code",
    "analysis_neighborhood"
]

for column in text_columns:
    if column in df.columns:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )

# Create useful analytical fields
df["inspection_year"] = df["inspection_date"].dt.year

df["days_request_to_appointment"] = (
    df["appointment_date"] - df["request_date"]
).dt.days

# Negative values are data-quality issues
negative_waits = (
    df["days_request_to_appointment"] < 0
).sum()

print(
    f"Negative request-to-appointment durations: "
    f"{negative_waits:,}"
)

# Save the prepared inspection event table
df.to_csv(
    output_path,
    index=False
)

print()
print(f"Prepared inspection rows: {len(df):,}")
print(
    f"Unique permit references: "
    f"{df['reference_number'].nunique():,}"
)
print(
    f"Inspection date coverage: "
    f"{df['inspection_date'].min()} "
    f"to "
    f"{df['inspection_date'].max()}"
)
print(f"Saved to: {output_path}")