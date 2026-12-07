from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import json
import time

layer_url = (
    "https://geo.sanjoseca.gov/server/rest/services/"
    "PLN/PLN_PermitsAndComplaints/MapServer/23/query"
)

output_path = Path(
    r"C:\Users\Harpa\Downloads\CP\data\raw"
    r"\san_jose_planning_permits_full.geojson"
)

page_size = 2000
offset = 0
all_features = []
seen_object_ids = set()

while True:
    parameters = {
        "where": "1=1",
        "outFields": "*",
        "returnGeometry": "true",
        "outSR": "4326",
        "orderByFields": "OBJECTID ASC",
        "resultOffset": offset,
        "resultRecordCount": page_size,
        "f": "geojson"
    }

    request_url = layer_url + "?" + urlencode(parameters)

    with urlopen(request_url, timeout=120) as response:
        result = json.load(response)

    features = result.get("features", [])

    if not features:
        break

    new_features = []

    for feature in features:
        object_id = feature.get("properties", {}).get("OBJECTID")

        if object_id not in seen_object_ids:
            seen_object_ids.add(object_id)
            new_features.append(feature)

    if not new_features:
        print("No new records returned. Stopping.")
        break

    all_features.extend(new_features)

    print(
        "Downloaded:",
        len(all_features),
        "records"
    )

    offset += len(features)

    if len(features) < page_size:
        break

    time.sleep(0.25)

output = {
    "type": "FeatureCollection",
    "features": all_features
}

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(output, file)

print("\nTotal San José records:", len(all_features))
print("Unique OBJECTIDs:", len(seen_object_ids))
print("Saved to:")
print(output_path)