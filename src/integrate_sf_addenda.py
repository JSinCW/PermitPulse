from pathlib import Path
import pandas as pd

sf_features_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\sf_modeling_features.csv"
)

sf_raw_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\raw\san_francisco_building_permits.csv"
)

addenda_features_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\sf_addenda_features.csv"
)

output_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\sf_integrated_2005_2024.csv"
)


def normalize_id(series):
    values = series.astype("string").str.strip()

    values = values.str.replace(
        r"\.0$",
        "",
        regex=True
    )

    return values


print("Loading SF modeling data...")

sf = pd.read_csv(
    sf_features_path,
    dtype={"Permit Number": "string"},
    low_memory=False
)

sf["Permit Number"] = normalize_id(
    sf["Permit Number"]
)

if "Filed Date" in sf.columns:
    sf = sf.drop(columns=["Filed Date"])


print("Loading Permit Number and Filed Date from raw SF data...")

filed_dates = pd.read_csv(
    sf_raw_path,
    usecols=["Permit Number", "Filed Date"],
    dtype={"Permit Number": "string"},
    low_memory=False
)

filed_dates["Permit Number"] = normalize_id(
    filed_dates["Permit Number"]
)

filed_dates["Filed Date"] = pd.to_datetime(
    filed_dates["Filed Date"],
    format="mixed",
    errors="coerce"
)

filed_dates = (
    filed_dates
    .dropna(subset=["Permit Number"])
    .drop_duplicates(subset=["Permit Number"])
)

print(
    "Unique SF permit IDs in modeling data:",
    sf["Permit Number"].nunique()
)

print(
    "Unique SF permit IDs in raw data:",
    filed_dates["Permit Number"].nunique()
)


print("Matching Filed Date to modeling data...")

sf = sf.merge(
    filed_dates,
    on="Permit Number",
    how="left",
    validate="many_to_one"
)

print(
    "Modeling rows with a Filed Date:",
    sf["Filed Date"].notna().sum()
)

print(
    "Modeling rows without a Filed Date:",
    sf["Filed Date"].isna().sum()
)


sf = sf[
    (sf["Filed Date"] >= "2005-01-01")
    & (sf["Filed Date"] < "2025-01-01")
].copy()

print("SF rows from 2005–2024:", len(sf))


print("Loading Addenda features...")

addenda = pd.read_csv(
    addenda_features_path,
    dtype={"application_number": "string"},
    low_memory=False
)

addenda["application_number"] = normalize_id(
    addenda["application_number"]
)

addenda = addenda.rename(
    columns={
        "application_number": "Permit Number"
    }
)


print("Joining Addenda features to SF permits...")

integrated = sf.merge(
    addenda,
    on="Permit Number",
    how="left",
    validate="many_to_one",
    indicator=True
)

integrated["has_routing_data"] = (
    integrated["_merge"] == "both"
)

integrated = integrated.drop(
    columns=["_merge"]
)

integrated.to_csv(
    output_path,
    index=False
)

print("\nIntegrated rows and columns:", integrated.shape)

print("\nPermits with routing data:")
print(
    integrated["has_routing_data"].value_counts()
)

print("\nFiled Date coverage:")
print("Earliest:", integrated["Filed Date"].min())
print("Latest:", integrated["Filed Date"].max())

print("\nSaved integrated file to:")
print(output_path)