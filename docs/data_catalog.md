# PermitPulse Data Catalog

## Overview

PermitPulse uses four San Francisco building-permit datasets for its final analysis. The datasets cover permit applications and related addenda, review, and inspection events.

## Source datasets

| Dataset | Source size | Record level and information |
|---|---:|---|
| Building Permits | 1,255,095 rows × 51 columns | Permit application records, including identifiers, project descriptions, permit details, dates, status, and location-related fields. |
| Building Permit Addenda with Routing | 4,007,501 rows × 20 columns | Addenda and routing events. A permit may have multiple records, including routing and department information. |
| Building Permit Application Review Metrics | 457,901 rows × 33 columns | Review records with information about review stages, departments, durations, and service-level measures. |
| Building Inspections | 710,252 rows × 33 columns | Inspection events associated with permits, including inspection details, dates, and outcomes. |

These dimensions describe the source snapshots before cleaning, date filtering, and modeling-specific eligibility rules. They should not be interpreted as the number of records in the final joined or modeling datasets.

## Analysis period and scope

The core permit analysis covers applications filed from 2005 through 2024. Available 2025 records were excluded from completed-duration comparisons because many were still open or lacked an issuance date.

Permit-contact data and regional datasets from San José, Alameda, HCD, and ABAG/MTC were not included in the final four-dataset analysis because their coverage and record structures did not align with the San Francisco permit data.

## Record linkage and preparation

Permit identifiers were reviewed during preparation, and one valid permit record was retained for permit-level analysis. Addenda, review, and inspection records were linked using permit or reference identifiers and retained at their event level. Multiple event records for one permit were not treated as duplicate permits.

Preparation included standardizing labels and date fields and reviewing missing values, identifiers, date ranges, and invalid or negative durations. Counts shown above are source counts; cleaning and eligibility rules change the size of the analytical datasets.

## Feature information

The source data include project descriptions, permit and review categories, dates, routing and department details, inspection information, and service-level measures. Modeling features were derived from selected project descriptions and historical permit and review fields. Their engineering and use are described in the project methodology.
