import pandas as pd

contacts_path = "data/raw/sf_permit_contacts.csv"
permits_path = "data/processed/sf_integrated_2005_2024.csv"

contacts = pd.read_csv(
    contacts_path,
    usecols=["Permit Number"],
    dtype={"Permit Number": "string"}
)

permits = pd.read_csv(
    permits_path,
    usecols=["Permit Number"],
    dtype={"Permit Number": "string"}
)

contact_ids = set(
    contacts["Permit Number"]
    .dropna()
    .str.strip()
    .unique()
)

permit_ids = set(
    permits["Permit Number"]
    .dropna()
    .str.strip()
    .unique()
)

matched_ids = permit_ids.intersection(contact_ids)

print("Unique SF permits:", len(permit_ids))
print("Unique permits with contact data:", len(matched_ids))
print("Unique permits without contact data:", len(permit_ids - matched_ids))

coverage = len(matched_ids) / len(permit_ids) * 100

print(f"\nUnique permit contact coverage: {coverage:.2f}%")