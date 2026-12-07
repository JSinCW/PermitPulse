from pathlib import Path
import pandas as pd

# Project folder: C:\Users\Harpa\Downloads\CP
project_dir = Path(__file__).resolve().parents[1]

permits_path = (
    project_dir
    / "data"
    / "processed"
    / "sf_integrated_2005_2024.csv"
)

contacts_path = (
    project_dir
    / "data"
    / "processed"
    / "sf_contact_features.csv"
)

output_path = (
    project_dir
    / "data"
    / "processed"
    / "sf_integrated_contacts_2005_2024.csv"
)

print("Loading SF permit data...")
permits = pd.read_csv(
    permits_path,
    dtype={"Permit Number": "string"}
)

print("Loading contact features...")
contacts = pd.read_csv(
    contacts_path,
    dtype={"Permit Number": "string"}
)

# Standardize the join key
permits["Permit Number"] = permits["Permit Number"].str.strip()
contacts["Permit Number"] = contacts["Permit Number"].str.strip()

print(f"SF permit rows before join: {len(permits):,}")
print(f"Contact-feature rows: {len(contacts):,}")

# Confirm that contact data has only one row per permit
duplicate_contact_keys = contacts["Permit Number"].duplicated().sum()
print(f"Duplicate contact permit keys: {duplicate_contact_keys:,}")

# Perform the LEFT JOIN
merged = permits.merge(
    contacts,
    on="Permit Number",
    how="left",
    validate="many_to_one",
    indicator=True
)

# Create a flag showing whether contact information was found
merged["has_contact_data"] = (
    merged["_merge"] == "both"
).astype("int8")

# Count matching permit numbers
matched_rows = (merged["_merge"] == "both").sum()
matched_unique_permits = merged.loc[
    merged["has_contact_data"] == 1,
    "Permit Number"
].nunique()

total_unique_permits = permits["Permit Number"].nunique()
contact_coverage = (
    matched_unique_permits / total_unique_permits * 100
)

# Remove the temporary merge-status column
merged = merged.drop(columns=["_merge"])

# Save the result
merged.to_csv(output_path, index=False)

print()
print(f"Rows after join: {len(merged):,}")
print(f"Matched rows: {matched_rows:,}")
print(f"Unique SF permits: {total_unique_permits:,}")
print(f"Unique permits with contact data: {matched_unique_permits:,}")
print(f"Contact coverage: {contact_coverage:.2f}%")
print(f"Saved to: {output_path}")