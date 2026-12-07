import pandas as pd
import os

input_path = r"C:\Users\Harpa\Downloads\CP\data\raw\hcd_apr_table_a2.csv"
output_path = r"C:\Users\Harpa\Downloads\CP\data\raw\hcd_sf_sj.csv"

target_jurisdictions = {
    "SAN FRANCISCO",
    "SAN JOSE"
}

first_chunk = True
rows_saved = 0

for chunk in pd.read_csv(
    input_path,
    chunksize=100_000,
    low_memory=False
):
    filtered = chunk[
        chunk["JURIS_NAME"].isin(target_jurisdictions)
    ]

    if not filtered.empty:
        filtered.to_csv(
            output_path,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        rows_saved += len(filtered)
        first_chunk = False

print(f"Filtered rows saved: {rows_saved:,}")
print(f"Output file: {output_path}")