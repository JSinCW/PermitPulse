import json
import pandas as pd

file_path = r"C:\Users\Harpa\Downloads\CP\data\raw\san_jose_planning_permits.geojson"

# Open the GeoJSON file
with open(file_path, "r", encoding="utf-8") as file:
    geo_data = json.load(file)

# Extract permit properties from each geographic feature
records = [
    feature["properties"]
    for feature in geo_data["features"]
]

# Convert the records into a table
permits = pd.DataFrame(records)

print("Rows and columns:", permits.shape)

print("\nColumn names:")
print(permits.columns.tolist())

print("\nFirst five rows:")
print(permits.head())

print("\nMissing values:")
print(permits.isna().sum().sort_values(ascending=False).head(20))