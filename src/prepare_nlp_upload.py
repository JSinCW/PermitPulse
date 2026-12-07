import pandas as pd
from pathlib import Path


input_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\sf_modeling_nlp.csv"
)

output_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\sf_nlp_features_cloud.csv"
)


df = pd.read_csv(
    input_path,
    low_memory=False
)


if "Permit Number" in df.columns:
    permit_column = "Permit Number"
elif "permit_number" in df.columns:
    permit_column = "permit_number"
else:
    raise ValueError("Permit number column was not found.")


nlp_columns = [
    "description_length",
    "description_word_count",
    "description_missing",
    "has_adu_description",
    "has_structural_work",
    "has_foundation_work",
    "has_addition_work",
    "has_fire_work",
    "has_change_of_use",
    "has_demolition_work",
    "has_electrical_work",
    "has_plumbing_work",
    "has_mechanical_work",
    "has_roofing_work"
]


cloud_file = df[
    [permit_column] + nlp_columns
].copy()

cloud_file = cloud_file.rename(
    columns={
        permit_column: "permit_number"
    }
)

cloud_file["permit_number"] = (
    cloud_file["permit_number"]
    .astype("string")
    .str.strip()
)

rows_before = len(cloud_file)

cloud_file = cloud_file.dropna(
    subset=["permit_number"]
)

cloud_file = cloud_file.drop_duplicates(
    subset=["permit_number"]
)

print("Rows before deduplication:", rows_before)
print("Rows after deduplication:", len(cloud_file))
print("Unique permit numbers:", cloud_file["permit_number"].nunique())

cloud_file.to_csv(
    output_path,
    index=False
)

print("\nSaved cloud-ready NLP file to:")
print(output_path)