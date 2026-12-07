import os
import pandas as pd

input_path = r"C:\Users\Harpa\Downloads\CP\data\processed\sf_integrated_contacts_2005_2024.csv"
output_path = r"C:\Users\Harpa\Downloads\CP\data\processed\permit_filing_dates_cloud.csv"

first_chunk = True
total_rows = 0

for chunk in pd.read_csv(
    input_path,
    usecols=["Permit Number", "Filed Date"],
    dtype={"Permit Number": "string"},
    chunksize=100_000,
    low_memory=False
):
    filed_date = pd.to_datetime(
        chunk["Filed Date"],
        format="mixed",
        errors="coerce"
    )

    output = pd.DataFrame({
        "permit_number": chunk["Permit Number"],
        "filed_date": filed_date.dt.strftime("%Y-%m-%d %H:%M:%S"),
        "filed_year": filed_date.dt.year.astype("Int64")
    })

    output.to_csv(
        output_path,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False,
        na_rep=""
    )

    total_rows += len(output)
    first_chunk = False

file_size_mb = os.path.getsize(output_path) / (1024 * 1024)

print(f"Rows written: {total_rows:,}")
print(f"Cloud-ready file: {output_path}")
print(f"File size: {file_size_mb:.2f} MB")