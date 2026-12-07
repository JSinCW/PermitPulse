from pathlib import Path
import pandas as pd

input_path = Path("data/processed/sf_modeling_nlp.csv")

print("Loading modeling data...")
df = pd.read_csv(input_path, low_memory=False)

# Standardize column names
df.columns = [
    column.strip().lower().replace(" ", "_")
    for column in df.columns
]

print("\nRows and columns:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

required_columns = [
    "permit_number",
    "days_to_issue",
    "filed_date",
    "permit_category"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    print("\nMissing required columns:", missing_columns)
    raise SystemExit("Stop: required columns are missing.")

# Convert important fields
df["days_to_issue"] = pd.to_numeric(
    df["days_to_issue"],
    errors="coerce"
)

df["filed_date"] = pd.to_datetime(
    df["filed_date"],
    errors="coerce"
)

df["filed_year"] = df["filed_date"].dt.year

# Keep the core modeling period and valid durations
core = df[
    df["filed_year"].between(2005, 2024)
    & df["days_to_issue"].notna()
    & (df["days_to_issue"] >= 0)
].copy()

print("\nCore modeling rows:", len(core))
print(
    "Unique permits:",
    core["permit_number"].nunique()
)
print(
    "Duplicate permit rows:",
    core.duplicated("permit_number").sum()
)

print("\nRows per permit:")
print(
    core.groupby("permit_number")
    .size()
    .describe()
)

print("\nFiled-date coverage:")
print("Earliest:", core["filed_date"].min())
print("Latest:", core["filed_date"].max())

print("\nProcessing-time statistics:")
print(core["days_to_issue"].describe())

print("\nPermit categories:")
print(core["permit_category"].value_counts(dropna=False))

print("\nRows by filed year:")
print(core["filed_year"].value_counts().sort_index())

print("\nMissing-value percentages:")
print(
    core.isna()
    .mean()
    .mul(100)
    .sort_values(ascending=False)
    .head(20)
)