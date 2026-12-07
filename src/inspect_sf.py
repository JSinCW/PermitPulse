from pathlib import Path
import pandas as pd

# Location of the raw San Francisco CSV file
file_path = r"C:\Users\Harpa\Downloads\CP\data\raw\san_francisco_building_permits.csv"

# Read the CSV file
permits = pd.read_csv(file_path)

# Show basic information
print("Rows and columns:", permits.shape)

print("\nColumn names:")
print(permits.columns.tolist())

print("\nFirst five rows:")
print(permits.head())

#Check missing values
print("\nMissing values in each column:")
print(permits.isna().sum().sort_values(ascending=False).head(20))

# Check duplicates and important fields
important_columns = [
    "Permit Number",
    "Permit Type",
    "Permit Type Definition",
    "Permit Creation Date",
    "Filed Date",
    "Issued Date",
    "Completed Date",
    "Description",
    "Current Status",
    "Estimated Cost",
    "Proposed Units",
    "Zipcode",
    "Location"
]

print("\nMissing values in important columns:")
print(permits[important_columns].isna().sum())

print("\nDuplicate complete rows:")
print(permits.duplicated().sum())

print("\nUnique permit numbers:")
print(permits["Permit Number"].nunique())