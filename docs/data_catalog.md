# PermitPulse Data Catalog

## Project purpose

PermitPulse predicts permit-processing time, identifies delay risk, compares Bay Area jurisdictions, and estimates possible financial exposure.

## Source inventory

| Source | File | Role | Status |
|---|---|---|---|
| San Francisco DataSF | san_francisco_building_permits.csv | Main permit-delay model | Collected |
| San José GIS | san_jose_planning_permits.geojson | Cross-city comparison | Initial 2,000 records collected |
| California HCD APR | hcd_apr_table_a2.csv | Housing-development context | Collected |
| MTC/ABAG Housing Permits | Not downloaded yet | Regional Bay Area benchmark | Required |

## Source 1: San Francisco DataSF Permits

### Original file

san_francisco_building_permits.csv

### Purpose

This is the primary dataset for predicting permit-processing time and delay risk.

### Data grain

One row represents one San Francisco permit record.

### Original dimensions

- Rows: 1,255,095
- Columns: 51

### Important fields

- Permit Number
- Permit Type
- Permit Type Definition
- Permit Creation Date
- Filed Date
- Issued Date
- Completed Date
- Current Status
- Description
- Estimated Cost
- Existing Units
- Proposed Units
- Number of Existing Stories
- Number of Proposed Stories
- Existing Use
- Proposed Use
- ADU
- Zipcode
- Location
- Neighborhoods - Analysis Boundaries
- Supervisor District

### Date coverage

- Filed Date: 1901–February 5, 2025
- Issued Date: 1906–February 5, 2025
- Main modeling period: 2005–2024
- 2025 is partial and will not be used as a complete-year comparison

### Cleaning performed

- Parsed inconsistent date formats
- Created days_to_issue
- Created date_quality
- Identified missing dates
- Identified negative durations
- Removed invalid negative-duration records for modeling
- Preserved the original raw file

### Processed outputs

- sf_permits_prepared.csv
- sf_modeling.csv
- sf_modeling_features.csv

### Project role

Main permit-delay modeling dataset.

## SF processed files

| File | Purpose |
|---|---|
| sf_permits_prepared.csv | Parsed dates, days_to_issue, and date-quality labels |
| sf_modeling.csv | Valid records used for modeling |
| sf_modeling_features.csv | Modeling file plus permit categories |

## Main SF target

days_to_issue = Issued Date - Filed Date

## Planned SF modeling period

- Training: 2005–2020
- Validation: 2021–2022
- Testing: 2023–2024
- 2025 excluded because it is incomplete

## Source 2: San José GIS Planning Permits

### Original file

san_jose_planning_permits.geojson

### Purpose

This dataset will support cross-jurisdiction comparison between San José and San Francisco.

### Data grain

One row represents one San José planning-permit record or project folder.

### Current dimensions

- Rows: 2,000
- Columns: 31
- Note: This is only the first downloaded batch. The complete dataset still needs to be collected using pagination.

### Important fields

- OBJECTID
- FACILITYID
- INTID
- FOLDERNUM
- FOLDERDESC
- FOLDERNAME
- ADDRESS
- APN
- APPLICANT
- OWNERNAME
- WORKDESC
- SUBDESC
- ISSUEDATE
- FINALDATE
- REFERENCENUM
- ZONING
- PERMITSTATUS
- PERMITISSUE
- PERMITTYPE
- FOLDERYR
- INDATE
- GlobalID

### Date fields

- INDATE: application or input date
- ISSUEDATE: permit issue date
- FINALDATE: final or completion date

The date fields are stored as GIS timestamp values and must be converted into readable dates during ETL.

### Missing values found

- FINALDATE: approximately 1,452 missing
- ISSUEDATE: approximately 405 missing
- PROJECTMANAGER: approximately 325 missing
- NOTES: approximately 306 missing
- ISSUEUSER: approximately 214 missing
- APN: approximately 124 missing

### Project role

San José will be used for:

- comparing permit timelines;
- comparing permit categories;
- examining permit status;
- comparing zoning and project descriptions;
- validating whether SF patterns also appear in another city.

### Important limitation

The San José file is not yet complete. The GIS service limits each response to 2,000 records, so the full dataset must be downloaded through pagination before final analysis.

## Source 3: California HCD Annual Progress Report Data

### Original file

hcd_apr_table_a2.csv

### Purpose

This dataset provides housing-development context. It will help us compare permit activity, housing units, affordability, and development outcomes across jurisdictions.

It will not be used as the primary permit-processing-time dataset because its records and date definitions differ from the SF permit data.

### Data grain

One row represents a reported housing-development project or annual housing-development record.

### Original dimensions

- Rows: approximately 922,309
- Columns: 69

### Filtered files

#### HCD Bay Area file

A broader filtered file will include all available jurisdictions within the nine-county Bay Area:

- Alameda
- Contra Costa
- Marin
- Napa
- San Francisco
- San Mateo
- Santa Clara
- Solano
- Sonoma

Output file:

hcd_bay_area.csv

Purpose:

Regional comparison of housing-development activity, housing units, affordability, and development outcomes.

The final row count will be recorded after filtering.

#### HCD SF/SJ file

The existing file is:

hcd_sf_sj.csv

It contains:

- San José: 7,208 rows
- San Francisco: 5,899 rows
- Total: 13,107 rows

Purpose:

Focused comparison between our two primary jurisdictions.

Both filtered files will be retained. The Bay Area file is for regional benchmarking, while the SF/SJ file is for focused analysis.

### Time coverage

- 2018–2025

### Important fields

- JURIS_NAME
- CNTY_NAME
- YEAR
- APN
- STREET_ADDRESS
- PROJECT_NAME
- JURS_TRACKING_ID
- UNIT_CAT
- TENURE
- ENT_APPROVE_DT1
- BP_ISSUE_DT1
- CO_ISSUE_DT1
- NO_BUILDING_PERMITS
- NO_ENTITLEMENTS
- LATITUDE
- LONGITUDE
- STD_ADDRESS
- SCORE

The dataset also contains housing-unit counts by income category, such as:

- extremely low income;
- very low income;
- low income;
- moderate income;
- above moderate income.

### Data-quality observations

Several fields contain many missing values, including:

- density-bonus information;
- financial-assistance information;
- entitlement dates;
- project names;
- certificate-of-occupancy dates;
- notes;
- prior APNs.

### Project role

HCD will be used for:

- annual housing-development trends;
- affordable versus market-rate housing comparisons;
- building-permit and certificate-of-occupancy context;
- jurisdiction-level benchmarking;
- supporting charts in the BI dashboard.

### Important limitation

HCD records should not be treated as directly equivalent to individual SF or San José permit records. HCD will be analyzed mainly at the jurisdiction-year or project-context level.

| San Francisco Building Permit Addenda with Routing | Detailed permit-review steps and department involvement | 

## Source 4: San Francisco Building Permit Addenda with Routing

### Purpose

This dataset provides detailed review-stage information for SF permits. It helps explain which departments and review stations may contribute to longer processing times.

### Data grain

One row represents one permit or addenda review step at a routing station.

### Important fields

- application_number
- addenda_number
- department or review station
- review status
- routing timestamps
- permit-related characteristics

### Project role

This source will be connected to the SF Building Permits dataset using the permit/application number.

It will help us:

- count review steps;
- identify departments involved;
- calculate review-stage durations;
- identify possible processing bottlenecks;
- improve delay explanations.

### Source limitation

The exact row count, columns, and date coverage will be documented after downloading and inspecting the file.