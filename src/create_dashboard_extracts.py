from pathlib import Path
import pandas as pd

input_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\sf_modeling_one_row.csv"
)

output_dir = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\dashboard_extracts"
)

output_dir.mkdir(parents=True, exist_ok=True)

history_path = output_dir / "dashboard_permit_history.csv"
category_path = output_dir / "dashboard_category_summary.csv"
year_path = output_dir / "dashboard_year_summary.csv"

safe_columns = [
    "permit_number",
    "permit_category",
    "filed_date",
    "days_to_issue",
    "estimated_cost",
    "existing_units",
    "proposed_units",
    "number_of_existing_stories",
    "number_of_proposed_stories",
    "plansets",
    "existing_use",
    "proposed_use",
    "application_submission_method",
    "supervisor_district",
    "neighborhoods_-_analysis_boundaries",
    "zipcode",
    "description_length",
    "description_word_count",
    "has_adu_description",
    "has_structural_work",
    "has_foundation_work",
    "has_addition_work",
    "has_fire_work",
    "has_change_of_use",
    "has_demolition_work",
    "has_electrical_work",
    "has_plumbing_work",
    "has_mechanical_work",
    "has_roofing_work",
]

header = pd.read_csv(input_path, nrows=0).columns.tolist()
use_columns = [column for column in safe_columns if column in header]

print(f"Columns selected: {len(use_columns)}")
print("Creating dashboard history file...")

first_chunk = True

for chunk in pd.read_csv(
    input_path,
    usecols=use_columns,
    chunksize=100_000,
    dtype={"permit_number": "string"},
    low_memory=False,
):
    filed_dates = pd.to_datetime(
        chunk["filed_date"],
        errors="coerce",
        format="mixed",
    )

    chunk["filed_date"] = filed_dates.dt.strftime("%Y-%m-%d")
    chunk["filed_year"] = filed_dates.dt.year
    chunk["filed_month"] = filed_dates.dt.month

    numeric_columns = [
        "days_to_issue",
        "estimated_cost",
        "existing_units",
        "proposed_units",
        "number_of_existing_stories",
        "number_of_proposed_stories",
        "plansets",
        "supervisor_district",
        "zipcode",
        "description_length",
        "description_word_count",
        "has_adu_description",
        "has_structural_work",
        "has_foundation_work",
        "has_addition_work",
        "has_fire_work",
        "has_change_of_use",
        "has_demolition_work",
        "has_electrical_work",
        "has_plumbing_work",
        "has_mechanical_work",
        "has_roofing_work",
    ]

    for column in numeric_columns:
        if column in chunk.columns:
            chunk[column] = pd.to_numeric(
                chunk[column],
                errors="coerce",
            )

    write_mode = "w" if first_chunk else "a"

    chunk.to_csv(
        history_path,
        mode=write_mode,
        header=first_chunk,
        index=False,
    )

    first_chunk = False

print("Dashboard history file created.")

history = pd.read_csv(
    history_path,
    dtype={"permit_number": "string"},
)

history["days_to_issue"] = pd.to_numeric(
    history["days_to_issue"],
    errors="coerce",
)

history = history[
    history["days_to_issue"].notna()
    & (history["days_to_issue"] >= 0)
].copy()

category_summary = (
    history.groupby("permit_category")
    .agg(
        total_permits=("permit_number", "nunique"),
        average_days=("days_to_issue", "mean"),
        median_days=("days_to_issue", "median"),
        p90_days=("days_to_issue", lambda x: x.quantile(0.90)),
    )
    .reset_index()
)

category_summary["permit_share_pct"] = (
    category_summary["total_permits"]
    / category_summary["total_permits"].sum()
    * 100
)

category_summary = category_summary.round(
    {
        "average_days": 1,
        "median_days": 1,
        "p90_days": 1,
        "permit_share_pct": 2,
    }
)

category_summary.to_csv(category_path, index=False)

year_summary = (
    history.groupby(["filed_year", "permit_category"])
    .agg(
        total_permits=("permit_number", "nunique"),
        average_days=("days_to_issue", "mean"),
        median_days=("days_to_issue", "median"),
        p90_days=("days_to_issue", lambda x: x.quantile(0.90)),
    )
    .reset_index()
    .round(1)
)

year_summary.to_csv(year_path, index=False)

print()
print("Dashboard extracts created:")
print(f"- {history_path}")
print(f"- {category_path}")
print(f"- {year_path}")
print()
print(f"Dashboard history rows: {len(history):,}")
print(f"Unique permits: {history['permit_number'].nunique():,}")
print()
print(category_summary)