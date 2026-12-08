# PermitPulse

**PermitPulse is a pre-filing planning tool for San Francisco building permits.** It uses historical permit data to help users explore a possible permit category, processing-time estimates, review patterns, and preparation guidance before applying.

## Project overview

Permit information is spread across public datasets and City guidance. PermitPulse brings historical permit, routing, review, and inspection information together in a Streamlit application. Users can enter a project description, review a suggested permit category and timing estimate, explore historical review information, and estimate potential costs associated with delay.

PermitPulse is intended for early planning. Its estimates are based on historical data and do not represent an official City decision, guaranteed deadline, or official permit fee.

## Key findings

- The permit-category text classifier performed better than the majority-category baseline on macro-F1.
- The over-the-counter (OTC) timing model outperformed its majority-bucket baseline on accuracy, balanced accuracy, and macro-F1. It assigns one of three historical timing buckets: same day, 1–30 days, or more than 30 days.
- For the four trained non-OTC categories, the evaluated P90 estimates had coverage between 97.33% and 100%.
- Historical review durations differed substantially by stage. First Reviews had a median of 123 days and a P90 of 567 days; 20.34% met the 30-day SLA target. Rechecks had a median of 4 days and a P90 of 38 days; 78.98% met the 14-day target.

These are historical findings and model evaluation results. They do not establish the causes of delays or predict an exact outcome for an individual application.

## Methods

The project prepared and analyzed four San Francisco datasets:

- Building Permits
- Building Permit Addenda with Routing
- Building Permit Application Review Metrics
- Building Inspections

The workflow standardized and prepared the data, retained addenda, review, and inspection records at their event level, and developed predictive methods for category suggestions and processing-time estimates. A separate review-risk model was developed in BigQuery to study delayed review events. The application presents historical review patterns rather than a personalized review-risk score.

## Repository contents

- `app.py` — Streamlit application
- `src/` — data preparation, analysis, and modeling scripts
- `data/models/` — model artifacts used by the application
- `docs/data_catalog.md` — dataset descriptions and data notes
- `docs/PermitPulse_Final_Report.pdf` — full project report

## Limitations

PermitPulse focuses on San Francisco and reflects the coverage and quality of the available historical records. Processing times can vary by project and review pathway. The estimates are planning aids and should be checked against current City guidance.

## Full report

The full report describes the data, preparation, modeling, evaluation, results, limitations, and project contributions.

[Read the PermitPulse final report](docs/PermitPulse_Final_Report.pdf)
