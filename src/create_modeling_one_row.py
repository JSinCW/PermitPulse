from pathlib import Path
import pandas as pd


input_path = Path("data/processed/sf_modeling_nlp.csv")
output_path = Path("data/processed/sf_modeling_one_row.csv")


print("Loading modeling data...")

df = pd.read_csv(
    input_path,
    low_memory=False
)

# Standardize column names
df.columns = [
    column.strip().lower().replace(" ", "_")
    for column in df.columns
]

# Standardize important fields
df["permit_number"] = (
    df["permit_number"]
    .astype("string")
    .str.strip()
)

df["primary_address_flag"] = (
    df["primary_address_flag"]
    .astype("string")
    .str.strip()
    .str.upper()
)

df["days_to_issue"] = pd.to_numeric(
    df["days_to_issue"],
    errors="coerce"
)

df["filed_date"] = pd.to_datetime(
    df["filed_date"],
    format="mixed",
    errors="coerce"
)

df["filed_year"] = df["filed_date"].dt.year

print("Rows before filtering:", len(df))
print(
    "Unique permits before filtering:",
    df["permit_number"].nunique()
)

# Count source records belonging to each permit
df["permit_row_count"] = (
    df.groupby("permit_number")["permit_number"]
    .transform("size")
)

# Keep the primary row for repeated permits.
# Keep the only row for permits that appear once.
df["is_primary_row"] = (
    (df["permit_row_count"] == 1)
    | (df["primary_address_flag"] == "Y")
)

df = df[df["is_primary_row"]].copy()

# Keep valid permits in the core modeling period
df = df[
    df["filed_year"].between(2005, 2024)
    & df["days_to_issue"].notna()
    & (df["days_to_issue"] >= 0)
].copy()

# Remove helper columns; they are not model features
df.drop(
    columns=[
        "permit_row_count",
        "is_primary_row"
    ],
    inplace=True
)

# Confirm one row per permit
duplicate_count = df["permit_number"].duplicated().sum()

if duplicate_count > 0:
    raise ValueError(
        f"Duplicate permits remain: {duplicate_count}"
    )

print("\nRows after primary-row selection:", len(df))
print(
    "Unique permits after primary-row selection:",
    df["permit_number"].nunique()
)
print("Remaining duplicate permit rows:", duplicate_count)

print("\nDate coverage:")
print("Earliest:", df["filed_date"].min())
print("Latest:", df["filed_date"].max())

print("\nPermit categories:")
print(
    df["permit_category"]
    .value_counts(dropna=False)
)

print("\nProcessing-time statistics:")
print(df["days_to_issue"].describe())

df.to_csv(
    output_path,
    index=False
)

print("\nSaved one-row-per-permit modeling file to:")
print(output_path)