import os
import pandas as pd

input_path = r"C:\Users\Harpa\Downloads\CP\data\processed\sf_permits_prepared.csv"
output_path = r"C:\Users\Harpa\Downloads\CP\data\processed\sf_modeling.csv"

first_chunk = True
total_rows = 0
kept_rows = 0
removed_rows = 0

for chunk in pd.read_csv(
    input_path,
    chunksize=100_000,
    low_memory=False
):
    total_rows += len(chunk)

    clean_chunk = chunk[
        chunk["days_to_issue"].notna()
        & (chunk["days_to_issue"] >= 0)
    ].copy()

    kept_rows += len(clean_chunk)
    removed_rows += len(chunk) - len(clean_chunk)

    clean_chunk.to_csv(
        output_path,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False
    )

    first_chunk = False

print(f"Total rows read: {total_rows:,}")
print(f"Rows kept for modeling: {kept_rows:,}")
print(f"Rows excluded: {removed_rows:,}")
print(f"Saved to: {output_path}")