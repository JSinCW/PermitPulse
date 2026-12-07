import pandas as pd

file_path = "data/raw/sf_permit_contacts.csv"

df = pd.read_csv(
    file_path,
    low_memory=False
)

print("Rows and columns:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isna().sum().sort_values(ascending=False).head(20))

print("\nDuplicate complete rows:")
print(df.duplicated().sum())

print("\nUnique values in role-related columns:")

for column in df.columns:
    if any(word in column.lower() for word in ["role", "type", "contact"]):
        print(f"\n{column}:")
        print(df[column].value_counts(dropna=False).head(15))

print("\nPotential permit/application columns:")

for column in df.columns:
    if any(word in column.lower() for word in ["permit", "application", "bpa"]):
        print(column)
        print("Unique values:", df[column].nunique(dropna=True))
        print("Missing values:", df[column].isna().sum())