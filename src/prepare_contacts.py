import pandas as pd

input_path = "data/raw/sf_permit_contacts.csv"
output_path = "data/processed/sf_contact_features.csv"

print("Loading contact data...")

df = pd.read_csv(
    input_path,
    dtype="string",
    low_memory=False
)

print("Rows loaded:", len(df))

# Clean key fields
df["Permit Number"] = df["Permit Number"].str.strip()
df["Role"] = df["Role"].fillna("").str.strip().str.lower()

# Create contact-level indicators
df["is_contractor"] = (
    df["Role"].str.contains("contractor", na=False)
).astype(int)

df["is_architect"] = (
    df["Role"].str.contains("architect", na=False)
).astype(int)

df["is_engineer"] = (
    df["Role"].str.contains("engineer", na=False)
).astype(int)

df["is_designer"] = (
    df["Role"].str.contains("designer", na=False)
).astype(int)

df["is_applicant"] = (
    df["Is Applicant"]
    .fillna("")
    .str.upper()
    .isin(["Y", "YES", "TRUE", "1"])
).astype(int)

df["has_license"] = (
    df["License1"].notna() |
    df["License2"].notna()
).astype(int)

df["has_business_license"] = (
    df["SF Business License Number"].notna()
).astype(int)

df["has_firm"] = (
    df["Firm Name"].notna()
).astype(int)

# Create one row per permit
features = (
    df.groupby("Permit Number", as_index=False)
    .agg(
        contact_count=("ID", "count"),
        unique_roles=("Role", "nunique"),
        contractor_count=("is_contractor", "sum"),
        architect_count=("is_architect", "sum"),
        engineer_count=("is_engineer", "sum"),
        designer_count=("is_designer", "sum"),
        applicant_count=("is_applicant", "sum"),
        licensed_contact_count=("has_license", "sum"),
        business_license_count=("has_business_license", "sum"),
        firm_contact_count=("has_firm", "sum"),
        unique_firms=("Firm Name", lambda x: x.dropna().nunique())
    )
)

# Higher-level summary features
features["has_contractor"] = (
    features["contractor_count"] > 0
).astype(int)

features["has_architect"] = (
    features["architect_count"] > 0
).astype(int)

features["has_engineer"] = (
    features["engineer_count"] > 0
).astype(int)

features["has_professional_team"] = (
    features["has_contractor"]
    | features["has_architect"]
    | features["has_engineer"]
).astype(int)

# Save the permit-level contact features
features.to_csv(output_path, index=False)

print("\nRows after aggregation:", len(features))
print("Columns created:")
print(features.columns.tolist())

print("\nContact-count statistics:")
print(features["contact_count"].describe())

print("\nProfessional team summary:")
print(features["has_professional_team"].value_counts())

print("\nSaved to:")
print(output_path)