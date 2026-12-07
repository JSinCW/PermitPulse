import pandas as pd

input_path = r"C:\Users\Harpa\Downloads\CP\data\processed\sf_modeling.csv"
output_path = r"C:\Users\Harpa\Downloads\CP\data\processed\sf_modeling_features.csv"

first_chunk = True

for chunk in pd.read_csv(
    input_path,
    chunksize=100_000,
    low_memory=False
):
    definition = (
        chunk["Permit Type Definition"]
        .fillna("")
        .str.lower()
    )

    # Broad grouping
    chunk["permit_group"] = "Other"

    chunk.loc[
        definition.str.contains("otc"),
        "permit_group"
    ] = "Over-the-counter"

    # More detailed categories
    chunk["permit_category"] = "Other"

    chunk.loc[
        definition.str.contains("addition|alteration|repair"),
        "permit_category"
    ] = "Alterations/repairs"

    chunk.loc[
        definition.str.contains("new construction"),
        "permit_category"
    ] = "New construction"

    chunk.loc[
        definition.str.contains("demolition"),
        "permit_category"
    ] = "Demolition"

    chunk.loc[
        definition.str.contains("sign"),
        "permit_category"
    ] = "Signs"

    # OTC comes last so it overrides overlapping descriptions
    chunk.loc[
        definition.str.contains("otc"),
        "permit_category"
    ] = "Over-the-counter"

    chunk.to_csv(
        output_path,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False
    )

    first_chunk = False

print(f"Saved enhanced file to: {output_path}")