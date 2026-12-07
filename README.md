# PermitPulse

PermitPulse is a pre-filing planning tool for San Francisco building permit projects. It combines historical permit and review information with official City guidance to help users explore possible permit categories, review pathways, processing-time ranges, and preparation steps. Its estimates support planning; they are not City determinations or guaranteed deadlines.

## Repository contents

- `app.py` — Streamlit application
- `src/` — data preparation, feature engineering, model, and analysis scripts
- `data/models/` — trained model files used by the application
- `docs/data_catalog.md` — dataset documentation

## Data and BigQuery

Raw and processed data files are excluded from this repository. BigQuery models and views support the historical review analysis; access may require Google Cloud permissions.

## Project note

PermitPulse is an academic planning tool and does not replace official guidance from San Francisco departments.
