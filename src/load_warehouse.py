from pathlib import Path
import re
import sqlite3
import pandas as pd


# ---------------------------------------------------------
# 1. Project paths
# ---------------------------------------------------------

project_dir = Path(__file__).resolve().parents[1]

processed_dir = project_dir / "data" / "processed"
warehouse_dir = project_dir / "data" / "warehouse"

warehouse_dir.mkdir(parents=True, exist_ok=True)

database_path = warehouse_dir / "permitpulse.db"


# ---------------------------------------------------------
# 2. Convert column names to database-friendly names
# ---------------------------------------------------------

def clean_column_names(df):
    new_names = []
    used_names = {}

    for column in df.columns:
        cleaned = re.sub(
            r"[^a-zA-Z0-9]+",
            "_",
            str(column)
        ).strip("_").lower()

        if cleaned == "":
            cleaned = "unknown_column"

        # Prevent duplicate column names
        if cleaned in used_names:
            used_names[cleaned] += 1
            cleaned = f"{cleaned}_{used_names[cleaned]}"
        else:
            used_names[cleaned] = 0

        new_names.append(cleaned)

    df.columns = new_names
    return df


# ---------------------------------------------------------
# 3. Load a CSV file into a SQLite table
# ---------------------------------------------------------

def load_csv_to_sqlite(
    csv_path,
    table_name,
    connection,
    chunksize=50_000
):
    print(f"\nLoading {csv_path.name}...")
    print(f"Destination table: {table_name}")

    first_chunk = True
    total_rows = 0

    for chunk in pd.read_csv(
        csv_path,
        chunksize=chunksize,
        low_memory=False
    ):
        chunk = clean_column_names(chunk)

        # Add each chunk to SQLite
        chunk.to_sql(
            table_name,
            connection,
            if_exists="replace" if first_chunk else "append",
            index=False
        )

        total_rows += len(chunk)
        first_chunk = False

        print(
            f"Rows loaded so far: {total_rows:,}",
            end="\r"
        )

    print()
    print(
        f"Finished {table_name}: "
        f"{total_rows:,} rows"
    )


# ---------------------------------------------------------
# 4. Open the SQLite warehouse
# ---------------------------------------------------------

connection = sqlite3.connect(database_path)


# ---------------------------------------------------------
# 5. Load the four prepared source tables
# ---------------------------------------------------------

permit_file = (
    processed_dir
    / "sf_integrated_contacts_2005_2024.csv"
)

review_file = (
    processed_dir
    / "sf_addenda_features.csv"
)

contact_file = (
    processed_dir
    / "sf_contact_features.csv"
)

inspection_file = (
    processed_dir
    / "sf_inspections_prepared.csv"
)


load_csv_to_sqlite(
    permit_file,
    "fact_permit",
    connection
)

load_csv_to_sqlite(
    review_file,
    "fact_review_summary",
    connection
)

load_csv_to_sqlite(
    contact_file,
    "fact_contact_summary",
    connection
)

load_csv_to_sqlite(
    inspection_file,
    "fact_inspection_event",
    connection
)


# ---------------------------------------------------------
# 6. Create a permit-type dimension
# ---------------------------------------------------------

print("\nCreating dim_permit_type...")

permit_data = pd.read_csv(
    permit_file,
    low_memory=False
)

permit_data = clean_column_names(permit_data)

permit_type_columns = [
    column for column in [
        "permit_type",
        "permit_type_definition",
        "permit_category"
    ]
    if column in permit_data.columns
]

if permit_type_columns:
    dim_permit_type = (
        permit_data[permit_type_columns]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    dim_permit_type.insert(
        0,
        "permit_type_key",
        range(1, len(dim_permit_type) + 1)
    )

    dim_permit_type.to_sql(
        "dim_permit_type",
        connection,
        if_exists="replace",
        index=False
    )

    print(
        f"Permit-type dimension rows: "
        f"{len(dim_permit_type):,}"
    )


# ---------------------------------------------------------
# 7. Create a location dimension
# ---------------------------------------------------------

print("\nCreating dim_location...")

location_columns = [
    column for column in [
        "zipcode",
        "neighborhoods_analysis_boundaries",
        "supervisor_district"
    ]
    if column in permit_data.columns
]

if location_columns:
    dim_location = (
        permit_data[location_columns]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    dim_location.insert(
        0,
        "location_key",
        range(1, len(dim_location) + 1)
    )

    dim_location.to_sql(
        "dim_location",
        connection,
        if_exists="replace",
        index=False
    )

    print(
        f"Location dimension rows: "
        f"{len(dim_location):,}"
    )


# ---------------------------------------------------------
# 8. Create a date dimension
# ---------------------------------------------------------

print("\nCreating dim_date...")

date_columns = [
    column for column in permit_data.columns
    if "date" in column.lower()
    and "data_as_of" not in column.lower()
    and "data_loaded_at" not in column.lower()
]

date_values = []

for column in date_columns:
    parsed_dates = pd.to_datetime(
        permit_data[column],
        format="mixed",
        errors="coerce"
    )

    date_values.extend(
        parsed_dates.dropna()
        .dt.normalize()
        .tolist()
    )

if date_values:
    dim_date = pd.DataFrame({
        "calendar_date": sorted(set(date_values))
    })

    dim_date["date_key"] = (
        dim_date["calendar_date"]
        .dt.strftime("%Y%m%d")
        .astype(int)
    )

    dim_date["year"] = (
        dim_date["calendar_date"]
        .dt.year
    )

    dim_date["month"] = (
        dim_date["calendar_date"]
        .dt.month
    )

    dim_date["quarter"] = (
        dim_date["calendar_date"]
        .dt.quarter
    )

    dim_date["day_of_week"] = (
        dim_date["calendar_date"]
        .dt.day_name()
    )

    dim_date.to_sql(
        "dim_date",
        connection,
        if_exists="replace",
        index=False
    )

    print(
        f"Date dimension rows: "
        f"{len(dim_date):,}"
    )


# ---------------------------------------------------------
# 9. Create useful indexes
# ---------------------------------------------------------

print("\nCreating indexes...")

index_statements = [
    """
    CREATE INDEX IF NOT EXISTS
    idx_fact_permit_permit_number
    ON fact_permit(permit_number)
    """,

    """
    CREATE INDEX IF NOT EXISTS
    idx_review_application_number
    ON fact_review_summary(application_number)
    """,

    """
    CREATE INDEX IF NOT EXISTS
    idx_contact_permit_number
    ON fact_contact_summary(permit_number)
    """,

    """
    CREATE INDEX IF NOT EXISTS
    idx_inspection_reference_number
    ON fact_inspection_event(reference_number)
    """
]

for statement in index_statements:
    try:
        connection.execute(statement)
    except sqlite3.OperationalError as error:
        print(f"Index warning: {error}")


# ---------------------------------------------------------
# 10. Verify warehouse tables
# ---------------------------------------------------------

print("\nWarehouse table counts:")

tables = [
    "fact_permit",
    "fact_review_summary",
    "fact_contact_summary",
    "fact_inspection_event",
    "dim_permit_type",
    "dim_location",
    "dim_date"
]

for table in tables:
    try:
        count = connection.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        print(f"{table}: {count:,} rows")

    except sqlite3.OperationalError:
        print(f"{table}: table was not created")


connection.commit()
connection.close()

print()
print(f"SQLite warehouse saved to:")
print(database_path)