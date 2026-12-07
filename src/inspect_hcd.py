import pandas as pd

file_path = r"C:\Users\Harpa\Downloads\CP\data\raw\hcd_apr_table_a2.csv"

df = pd.read_csv(file_path, nrows=5)

print("Column names:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

#Check for missing values
total_rows = 0
missing_counts = None

for chunk in pd.read_csv(
    file_path,
    chunksize=100_000,
    low_memory=False
):
    total_rows += len(chunk)

    chunk_missing = chunk.isna().sum()

    if missing_counts is None:
        missing_counts = chunk_missing
    else:
        missing_counts = missing_counts.add(
            chunk_missing,
            fill_value=0
        )

print(f"\nTotal rows: {total_rows:,}")

print("\nColumns with the most missing values:")
print(
    missing_counts
    .sort_values(ascending=False)
    .head(20)
)

jurisdictions = set()

for chunk in pd.read_csv(
    file_path,
    usecols=["JURIS_NAME"],
    chunksize=100_000,
    low_memory=False
):
    jurisdictions.update(
        chunk["JURIS_NAME"].dropna().unique()
    )

print("\nRelevant jurisdictions:")

for jurisdiction in sorted(jurisdictions):
    if any(
        word in jurisdiction.upper()
        for word in ["SAN FRANCISCO", "SAN JOSE", "ALAMEDA", "OAKLAND", "FREMONT"]
    ):
        print(jurisdiction)