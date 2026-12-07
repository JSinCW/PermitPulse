from pathlib import Path
import pandas as pd


input_path = Path("data/processed/sf_modeling_nlp.csv")


def normalize_column(column_name):
    return (
        column_name
        .strip()
        .lower()
        .replace(" ", "_")
    )


columns_needed = {
    "permit_number",
    "days_to_issue",
    "filed_date",
    "issued_date",
    "completed_date",
    "permit_category",
    "permit_type",
    "record_id",
    "primary_address_flag",
    "permit_creation_date",
    "current_status_date",
    "description",
}


print("Reading column names...")

header = pd.read_csv(
    input_path,
    nrows=0
)

# Find the original CSV names corresponding to our normalized names
selected_raw_columns = []

for raw_column in header.columns:
    normalized_column = normalize_column(raw_column)

    if normalized_column in columns_needed:
        selected_raw_columns.append(raw_column)

found_normalized_columns = {
    normalize_column(column)
    for column in selected_raw_columns
}

missing_columns = columns_needed - found_normalized_columns

if missing_columns:
    print("Missing columns:", missing_columns)
    raise SystemExit("Stop: required columns are missing.")


print("Loading duplicate-audit columns...")

df = pd.read_csv(
    input_path,
    usecols=selected_raw_columns,
    low_memory=False
)

# Normalize the columns after loading
df.columns = [
    normalize_column(column)
    for column in df.columns
]

print("Rows loaded:", len(df))
print("Columns loaded:", df.columns.tolist())

print(
    "Exact duplicate rows:",
    df.duplicated().sum()
)

# Count records for each permit
permit_counts = df["permit_number"].value_counts()

duplicate_permit_ids = permit_counts[
    permit_counts > 1
].index

duplicates = df[
    df["permit_number"].isin(duplicate_permit_ids)
].copy()

print(
    "Rows belonging to duplicated permits:",
    len(duplicates)
)

print(
    "Duplicated permit numbers:",
    duplicates["permit_number"].nunique()
)

# Summarize each duplicated permit
duplicate_summary = (
    duplicates
    .groupby("permit_number")
    .agg(
        row_count=("permit_number", "size"),
        unique_targets=("days_to_issue", "nunique"),
        unique_filed_dates=("filed_date", "nunique"),
        unique_issued_dates=("issued_date", "nunique"),
        unique_categories=("permit_category", "nunique"),
        unique_record_ids=("record_id", "nunique"),
    )
    .reset_index()
)

print("\nDuplicate-group summary:")
print(duplicate_summary.describe())

print(
    "\nGroups with different processing-time targets:",
    (duplicate_summary["unique_targets"] > 1).sum()
)

print(
    "Groups with different filed dates:",
    (duplicate_summary["unique_filed_dates"] > 1).sum()
)

print(
    "Groups with different issued dates:",
    (duplicate_summary["unique_issued_dates"] > 1).sum()
)

print(
    "Groups with different categories:",
    (duplicate_summary["unique_categories"] > 1).sum()
)

# Display examples
print("\nMost duplicated permits:")

most_duplicated = (
    duplicate_summary
    .sort_values("row_count", ascending=False)
    .head(5)
)

print(most_duplicated)

for permit_number in most_duplicated["permit_number"]:
    print(f"\nRecords for permit {permit_number}:")

    print(
        duplicates[
            duplicates["permit_number"] == permit_number
        ].to_string(index=False)
    )

duplicates["is_primary"] = (
    duplicates["primary_address_flag"]
    .astype("string")
    .str.strip()
    .str.upper()
    .eq("Y")
)

primary_counts = (
    duplicates
    .groupby("permit_number")["is_primary"]
    .sum()
    .reset_index(name="primary_row_count")
)

print("\nPrimary-row check:")
print(
    primary_counts["primary_row_count"]
    .value_counts()
    .sort_index()
)

print(
    "\nDuplicate permits with exactly one primary row:",
    (primary_counts["primary_row_count"] == 1).sum()
)

print(
    "Duplicate permits with no primary row:",
    (primary_counts["primary_row_count"] == 0).sum()
)

print(
    "Duplicate permits with multiple primary rows:",
    (primary_counts["primary_row_count"] > 1).sum()
)