import pandas as pd
from pathlib import Path

file_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\raw\sf_review_metrics.csv"
)

df = pd.read_csv(file_path, low_memory=False)

print("Rows and columns:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isna().sum().sort_values(ascending=False).head(20))

print("\nUnique values for likely stage columns:")
for column in df.columns:
    if "stage" in column.lower() or "department" in column.lower():
        print(f"\n{column}:")
        print(df[column].value_counts(dropna=False).head(15))

print("\nPotential ID columns:")
for column in df.columns:
    if any(word in column.lower() for word in ["permit", "application", "project", "id", "number"]):
        print(column, "unique values:", df[column].nunique())


print("\nChecking join to SF Building Permits...")

permit_file = Path(
    r"C:\Users\Harpa\Downloads\CP\data\raw\san_francisco_building_permits.csv"
)

permits = pd.read_csv(
    permit_file,
    usecols=["Permit Number"],
    dtype={"Permit Number": "string"},
    low_memory=False
)

review_ids = set(
    df["bpa"].dropna().astype(str).str.strip()
)

permit_ids = set(
    permits["Permit Number"].dropna().astype(str).str.strip()
)

matching_ids = review_ids.intersection(permit_ids)

matching_review_rows = df[
    df["bpa"].astype(str).str.strip().isin(permit_ids)
]

print("Unique review applications:", len(review_ids))
print("Unique SF permit numbers:", len(permit_ids))
print("Matching application IDs:", len(matching_ids))
print("Matching review rows:", len(matching_review_rows))
print(
    "Review-row match percentage:",
    round(len(matching_review_rows) / len(df) * 100, 2),
    "%"
)