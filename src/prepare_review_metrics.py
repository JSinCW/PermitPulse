import pandas as pd
from pathlib import Path


input_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\raw\sf_review_metrics.csv"
)

output_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\sf_review_metrics_prepared.csv"
)


print("Loading review metrics...")

df = pd.read_csv(
    input_path,
    low_memory=False
)


# -----------------------------
# Parse date columns
# -----------------------------

date_columns = [
    "filed_date",
    "arrive_date",
    "start_date",
    "due_date",
    "finish_date",
    "data_as_of",
    "data_loaded_at"
]

for column in date_columns:
    if column in df.columns:
        df[column] = pd.to_datetime(
            df[column],
            format="mixed",
            errors="coerce"
        )


# -----------------------------
# Clean identifiers
# -----------------------------

df["bpa"] = (
    df["bpa"]
    .astype("string")
    .str.strip()
)

df["bpa_addenda"] = (
    df["bpa_addenda"]
    .astype("string")
    .str.strip()
)


# -----------------------------
# Convert numeric columns
# -----------------------------

df["calendar_days"] = (
    df["calendar_days"]
    .astype("string")
    .str.replace(",", "", regex=False)
)

df["calendar_days"] = pd.to_numeric(
    df["calendar_days"],
    errors="coerce"
)

df["sla_days"] = pd.to_numeric(
    df["sla_days"],
    errors="coerce"
)


# -----------------------------
# Convert SLA field to Boolean
# -----------------------------

df["met_cal_sla"] = (
    df["met_cal_sla"]
    .astype("string")
    .str.strip()
    .str.lower()
    .map({
        "true": True,
        "false": False
    })
    .astype("boolean")
)


# -----------------------------
# Remove impossible future event dates
# -----------------------------

print("\nChecking future event dates...")

data_as_of_dates = df["data_as_of"].dt.normalize()

event_date_columns = [
    "filed_date",
    "arrive_date",
    "start_date",
    "finish_date"
]

for column in event_date_columns:

    future_dates = (
        df[column].notna()
        & (
            df[column].dt.normalize()
            > data_as_of_dates
        )
    )

    print(
        f"{column} future dates:",
        future_dates.sum()
    )

    df.loc[future_dates, column] = pd.NaT


# -----------------------------
# Flag core project period
# -----------------------------

df["in_core_period"] = (
    df["filed_date"]
    .dt.year
    .between(2005, 2024)
    .fillna(False)
)


# -----------------------------
# Check negative review durations
# -----------------------------

negative_days = (
    df["calendar_days"] < 0
)

print(
    "Negative calendar-day values:",
    negative_days.sum()
)

df.loc[
    negative_days,
    "calendar_days"
] = pd.NA


# -----------------------------
# Create review status fields
# -----------------------------

df["review_completed"] = (
    df["finish_date"].notna()
)

df["review_status"] = "In progress"

df.loc[
    df["review_completed"],
    "review_status"
] = "Completed"


df["sla_status"] = "Unknown"

completed_reviews = df["review_completed"]
sla_met = df["met_cal_sla"] == True
sla_missed = df["met_cal_sla"] == False

df.loc[
    completed_reviews & sla_met,
    "sla_status"
] = "Met"

df.loc[
    completed_reviews & sla_missed,
    "sla_status"
] = "Missed"


# -----------------------------
# Remove rows without an application ID
# -----------------------------

df = df[
    df["bpa"].notna()
].copy()


# -----------------------------
# Save cleaned file
# -----------------------------

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    output_path,
    index=False
)


# -----------------------------
# Print summary
# -----------------------------

print("\nRows after cleaning:", len(df))
print("Columns:", len(df.columns))
print("Unique applications:", df["bpa"].nunique())
print("Unique departments:", df["department"].nunique())
print("Unique stations:", df["station"].nunique())
print(
    "Completed review records:",
    df["review_completed"].sum()
)
print(
    "Records in core period 2005–2024:",
    df["in_core_period"].sum()
)


print("\nReview types:")
print(
    df["review_type"]
    .value_counts(dropna=False)
)


print("\nReview records by department:")
print(
    df["department"]
    .value_counts(dropna=False)
)


print("\nDate coverage:")

for column in [
    "filed_date",
    "arrive_date",
    "start_date",
    "finish_date"
]:
    print(
        f"{column} earliest:",
        df[column].min()
    )

    print(
        f"{column} latest:",
        df[column].max()
    )


print("\nSaved cleaned file to:")
print(output_path)