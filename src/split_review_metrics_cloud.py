import pandas as pd
from pathlib import Path


input_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\fact_review_metrics_cloud.csv"
)

output_folder = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed"
)

chunk_size = 200_000

for file_number, chunk in enumerate(
    pd.read_csv(
        input_path,
        chunksize=chunk_size,
        low_memory=False
    ),
    start=1
):
    output_path = output_folder / (
        f"fact_review_metrics_cloud_part{file_number}.csv"
    )

    chunk.to_csv(
        output_path,
        index=False
    )

    size_mb = output_path.stat().st_size / (1024 * 1024)

    print(
        f"Part {file_number}: "
        f"{len(chunk)} rows, "
        f"{size_mb:.2f} MB"
    )

print("\nFinished splitting the file.")