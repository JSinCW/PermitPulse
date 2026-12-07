import pandas as pd

file_path = r"C:\Users\Harpa\Downloads\CP\data\raw\hcd_sf_sj.csv"

df = pd.read_csv(file_path, low_memory=False)

print("Rows and columns:", df.shape)

print("\nRows by jurisdiction:")
print(df["JURIS_NAME"].value_counts())

print("\nRows by year:")
print(df["YEAR"].value_counts().sort_index())

print("\nSample of important fields:")
print(
    df[
        [
            "JURIS_NAME",
            "YEAR",
            "UNIT_CAT",
            "BP_ISSUE_DT1",
            "CO_ISSUE_DT1"
        ]
    ].head(10)
)

date_columns = [
    "ENT_APPROVE_DT1",
    "BP_ISSUE_DT1",
    "CO_ISSUE_DT1"
]

for column in date_columns:
    df[column] = pd.to_datetime(
        df[column],
        errors="coerce"
    )

coverage = (
    df.groupby("JURIS_NAME")[date_columns]
      .apply(lambda group: group.notna().mean() * 100)
)

print("\nDate coverage by jurisdiction (% non-missing):")
print(coverage.round(2))