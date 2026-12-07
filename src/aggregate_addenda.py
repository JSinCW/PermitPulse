from pathlib import Path
import pandas as pd

input_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\sf_addenda_prepared.csv"
)

output_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\sf_addenda_features.csv"
)

date_columns = [
    "arrive",
    "assign_date",
    "start_date",
    "in_hold_date",
    "out_hold_date",
    "finish_date",
    "approved_date"
]

columns_to_load = [
    "application_number",
    "addenda_number",
    "step",
    "station",
    "arrive",
    "assign_date",
    "start_date",
    "in_hold_date",
    "out_hold_date",
    "finish_date",
    "approved_date",
    "department",
    "addenda_status",
    "has_hold"
]

print("Loading cleaned Addenda/Routing data...")

df = pd.read_csv(
    input_path,
    usecols=columns_to_load,
    dtype={"application_number": "string"},
    low_memory=False
)

print("Rows loaded:", len(df))

for column in date_columns:
    df[column] = pd.to_datetime(
        df[column],
        format="mixed",
        errors="coerce"
    )

print("Aggregating routing records by application number...")

application_features = (
    df.groupby("application_number", as_index=False)
      .agg(
          review_record_count=("application_number", "size"),
          unique_review_steps=("step", "nunique"),
          unique_stations=("station", "nunique"),
          unique_departments=("department", "nunique"),
          hold_record_count=("has_hold", "sum"),
          first_arrive=("arrive", "min"),
          first_start=("start_date", "min"),
          last_finish=("finish_date", "max"),
          last_approved=("approved_date", "max"),
          completed_review_records=(
              "finish_date",
              lambda values: values.notna().sum()
          )
      )
)

application_features["review_duration_days"] = (
    application_features["last_finish"]
    - application_features["first_arrive"]
).dt.days

# Negative review durations are treated as invalid.
application_features.loc[
    application_features["review_duration_days"] < 0,
    "review_duration_days"
] = pd.NA

application_features.to_csv(
    output_path,
    index=False
)

print("\nRows after aggregation:", len(application_features))
print("Columns created:")
print(list(application_features.columns))

print("\nReview-duration statistics:")
print(
    application_features["review_duration_days"]
    .describe()
)

print("\nSaved file to:")
print(output_path)