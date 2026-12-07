from pathlib import Path
import pandas as pd

sf_features_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\processed\sf_modeling_features.csv"
)

addenda_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\raw\sf_permit_addenda_routing.csv"
)

# Load the SF modeling records and their engineered permit categories.
sf = pd.read_csv(
    sf_features_path,
    usecols=["Permit Number", "permit_category"],
    dtype={
        "Permit Number": "string",
        "permit_category": "string"
    },
    low_memory=False
)

sf["Permit Number"] = sf["Permit Number"].str.strip()

# Keep one row per permit number.
sf = (
    sf.dropna(subset=["Permit Number"])
      .drop_duplicates(subset=["Permit Number"])
)

sf_ids = set(sf["Permit Number"])

# Create a lookup from permit number to permit category.
category_lookup = dict(
    zip(sf["Permit Number"], sf["permit_category"])
)

matched_application_numbers = set()
total_addenda_rows = 0
matched_addenda_rows = 0
addenda_rows_by_category = {}

# Read the large Addenda file in chunks.
for chunk in pd.read_csv(
    addenda_path,
    usecols=["application_number"],
    dtype={"application_number": "string"},
    chunksize=100_000,
    low_memory=False
):
    application_ids = (
        chunk["application_number"]
        .dropna()
        .str.strip()
    )

    matches = application_ids.isin(sf_ids)

    total_addenda_rows += len(application_ids)
    matched_addenda_rows += int(matches.sum())

    matched_application_numbers.update(
        application_ids[matches].tolist()
    )

    # Assign each matching routing row to its SF permit category.
    categories = application_ids.map(category_lookup)
    category_counts = categories.value_counts(dropna=True)

    for category, count in category_counts.items():
        addenda_rows_by_category[category] = (
            addenda_rows_by_category.get(category, 0) + count
        )

# Mark which SF permits have routing information.
sf["has_routing"] = sf["Permit Number"].isin(
    matched_application_numbers
)

# Calculate permit-level routing coverage.
summary = (
    sf.groupby("permit_category")
      .agg(
          total_permits=("Permit Number", "count"),
          permits_with_routing=("has_routing", "sum")
      )
)

summary["routing_coverage_pct"] = (
    summary["permits_with_routing"]
    / summary["total_permits"]
    * 100
)

summary["matching_routing_rows"] = (
    summary.index.map(addenda_rows_by_category)
)

summary["matching_routing_rows"] = (
    summary["matching_routing_rows"].fillna(0).astype(int)
)

print("SF permits analyzed:", len(sf))
print("Addenda/Routing rows checked:", total_addenda_rows)
print("Matching Addenda/Routing rows:", matched_addenda_rows)

print("\nRouting coverage by permit category:")
print(summary.sort_values("total_permits", ascending=False))