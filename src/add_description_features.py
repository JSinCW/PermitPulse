import pandas as pd
from pathlib import Path


input_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\sf_modeling_features.csv"
)

output_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\sf_modeling_nlp.csv"
)


print("Loading SF modeling data...")

df = pd.read_csv(
    input_path,
    low_memory=False
)

if "Description" not in df.columns:
    raise ValueError(
        "The input file does not contain a Description column."
    )


# Clean description text
description = (
    df["Description"]
    .fillna("")
    .astype("string")
    .str.lower()
    .str.strip()
)


# General text features
df["description_length"] = description.str.len()

df["description_word_count"] = (
    description
    .str.split()
    .str.len()
)

df["description_missing"] = (
    description == ""
).astype(int)


# Keyword-based NLP features
keyword_features = {
    "has_adu_description": r"\badu\b|accessory dwelling",
    "has_structural_work": r"structural|seismic|retrofit|reinforc",
    "has_foundation_work": r"foundation|footing|basement",
    "has_addition_work": r"addition|addn|extension",
    "has_fire_work": r"fire|sprinkler|alarm",
    "has_change_of_use": r"change of use|change use|occupancy change",
    "has_demolition_work": r"demolition|demolish|remove existing",
    "has_electrical_work": r"electrical|electric|wiring|panel",
    "has_plumbing_work": r"plumbing|plumb|sewer|water heater",
    "has_mechanical_work": r"mechanical|hvac|furnace|air conditioning",
    "has_roofing_work": r"roof|reroof|re-roof"
}


for feature_name, pattern in keyword_features.items():
    df[feature_name] = (
        description
        .str.contains(
            pattern,
            regex=True,
            na=False
        )
        .astype(int)
    )


# Save enhanced modeling file
output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    output_path,
    index=False
)


print("\nRows:", len(df))
print("Columns:", len(df.columns))

print("\nNew NLP features:")

new_features = [
    "description_length",
    "description_word_count",
    "description_missing"
] + list(keyword_features.keys())

print(new_features)

print("\nKeyword matches:")

for feature in keyword_features:
    print(
        feature,
        df[feature].sum()
    )

print("\nSaved enhanced file to:")
print(output_path)