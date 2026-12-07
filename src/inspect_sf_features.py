import pandas as pd

file_path = r"C:\Users\Harpa\Downloads\CP\data\processed\sf_modeling.csv"

feature_columns = [
    "Permit Type",
    "Permit Type Definition",
    "Permit Creation Date",
    "Description",
    "Estimated Cost",
    "Existing Use",
    "Proposed Use",
    "Existing Units",
    "Proposed Units",
    "Number of Existing Stories",
    "Number of Proposed Stories",
    "Plansets",
    "Application Submission Method",
    "ADU",
    "Fire Only Permit",
    "Site Permit",
    "Supervisor District",
    "Neighborhoods - Analysis Boundaries",
    "Zipcode",
    "days_to_issue"
]

df = pd.read_csv(
    file_path,
    usecols=feature_columns,
    low_memory=False
)

print("Rows and columns:", df.shape)

print("\nMissing-value percentages:")
print(
    (df.isna().mean() * 100)
    .sort_values(ascending=False)
    .round(2)
)

print("\nUnique values in important categorical fields:")

for column in [
    "Permit Type Definition",
    "Existing Use",
    "Proposed Use",
    "Application Submission Method"
]:
    print(f"\n{column}:")
    print(df[column].value_counts(dropna=False).head(10))