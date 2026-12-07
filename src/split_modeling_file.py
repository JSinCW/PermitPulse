from pathlib import Path
import pandas as pd

input_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\sf_modeling_one_row.csv"
)

output_dir = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\bigquery_upload_parts_clean"
)

output_dir.mkdir(parents=True, exist_ok=True)

date_columns = [
    "permit_creation_date",
    "current_status_date",
    "filed_date",
    "issued_date",
    "completed_date",
    "first_construction_document_date",
    "last_permit_activity_date",
    "data_as_of",
    "data_loaded_at",
]

for part_number, chunk in enumerate(
    pd.read_csv(
        input_path,
        chunksize=100_000,
        dtype={"permit_number": "string"},
        low_memory=False,
    ),
    start=1,
):
    for column in date_columns:
        if column in chunk.columns:
            parsed_dates = pd.to_datetime(
                chunk[column],
                errors="coerce",
                format="mixed",
            )

            chunk[column] = parsed_dates.dt.strftime(
                "%Y-%m-%d %H:%M:%S"
            )

    output_path = output_dir / (
        f"sf_modeling_one_row_clean_part_{part_number:02d}.csv"
    )

    chunk.to_csv(output_path, index=False)

    size_mb = output_path.stat().st_size / (1024 * 1024)

    print(
        f"Created {output_path.name} | "
        f"Rows: {len(chunk):,} | "
        f"Size: {size_mb:.2f} MB"
    )

print("Finished creating cleaned upload files.")