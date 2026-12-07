from pathlib import Path
import re
import os
from html import escape

import pandas as pd
import requests
import streamlit as st

try:
    from google.cloud import bigquery
except Exception:
    bigquery = None

from src.model_router import predict_project


st.set_page_config(
    page_title="PermitPulse",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
EXTRACTS = PROCESSED / "dashboard_extracts"

BQ_PROJECT = os.getenv("PERMITPULSE_BQ_PROJECT", "permitpulse-sf")
BQ_DATASET = os.getenv("PERMITPULSE_BQ_DATASET", "permitpulse_sf")
BQ_REVIEW_TABLE_HINT = os.getenv("PERMITPULSE_BQ_REVIEW_TABLE", "")

DEPARTMENT_NAMES = {
    "DBI": "Department of Building Inspection",
    "DPW": "Department of Public Works",
    "DPH": "Department of Public Health",
    "PUC": "Public Utilities Commission",
    "SFFD": "San Francisco Fire Department",
    "CPC": "Planning Department",
    "REDEV": "Redevelopment/OCII-related review",
}


def department_label(value):
    code = str(value).strip()
    name = DEPARTMENT_NAMES.get(code)
    return f"{code} — {name}" if name else code


def _secret(name, default=None):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


@st.cache_resource
def get_bigquery_client():
    if bigquery is None:
        return None, "google-cloud-bigquery is not installed."

    try:
        service_account_info = _secret("gcp_service_account")
        if service_account_info:
            from google.oauth2 import service_account

            credentials = service_account.Credentials.from_service_account_info(
                dict(service_account_info)
            )
            return (
                bigquery.Client(project=BQ_PROJECT, credentials=credentials),
                "Streamlit service-account secrets",
            )

        return bigquery.Client(project=BQ_PROJECT), "Application Default Credentials"
    except Exception as error:
        return None, f"BigQuery authentication failed: {error}"


@st.cache_data(ttl=900, show_spinner=False)
def discover_bigquery_sources():
    client, auth_source = get_bigquery_client()
    if client is None:
        return {
            "connected": False,
            "message": auth_source,
            "tables": [],
            "columns": {},
        }

    try:
        table_sql = f"""
            SELECT table_name, table_type
            FROM `{BQ_PROJECT}.{BQ_DATASET}.INFORMATION_SCHEMA.TABLES`
            WHERE table_type IN ('BASE TABLE', 'VIEW', 'MATERIALIZED VIEW')
            ORDER BY table_name
        """
        table_rows = client.query(table_sql).result()
        tables = [dict(row) for row in table_rows]

        column_sql = f"""
            SELECT table_name, column_name
            FROM `{BQ_PROJECT}.{BQ_DATASET}.INFORMATION_SCHEMA.COLUMNS`
        """
        column_rows = client.query(column_sql).result()
        columns = {}
        for row in column_rows:
            columns.setdefault(row["table_name"], []).append(row["column_name"])

        return {
            "connected": True,
            "message": f"Connected with {auth_source}",
            "tables": tables,
            "columns": columns,
        }
    except Exception as error:
        return {
            "connected": False,
            "message": f"BigQuery connection succeeded, but metadata discovery failed: {error}",
            "tables": [],
            "columns": {},
        }


def choose_bigquery_review_source(metadata):
    if not metadata.get("connected"):
        return None

    tables = {row["table_name"]: row for row in metadata.get("tables", [])}
    columns_by_table = metadata.get("columns", {})

    if BQ_REVIEW_TABLE_HINT in tables:
        hinted_columns = {str(column).lower() for column in columns_by_table.get(BQ_REVIEW_TABLE_HINT, [])}
        if {"permit_category", "department"}.issubset(hinted_columns):
            return BQ_REVIEW_TABLE_HINT

    preferred = [
        "dashboard_delay_risk_stable",
        "dashboard_delay_risk",
        "dashboard_review_bottlenecks",
        "review_sla_summary",
        "review_sla_risk_summary",
        "fact_review_metrics",
        "building_permit_addenda_with_routing",
    ]

    best_name = None
    best_score = 0
    for table_name in tables:
        columns = {str(column).lower() for column in columns_by_table.get(table_name, [])}
        if not {"permit_category", "department"}.issubset(columns):
            continue
        score = 5
        if "review_type" in columns:
            score += 3
        if "delay_rate_pct" in columns:
            score += 3
        if "review_rows" in columns:
            score += 2
        if "unique_permits" in columns:
            score += 2
        if table_name in preferred:
            # Prefer the stable aggregate over the year-level table so the
            # app does not show duplicate department rows by filing year.
            score += 5 + (len(preferred) - preferred.index(table_name))
        if score > best_score:
            best_name = table_name
            best_score = score
    return best_name


@st.cache_data(ttl=900, show_spinner=False)
def query_bigquery_review_evidence(category):
    metadata = discover_bigquery_sources()
    source_table = choose_bigquery_review_source(metadata)
    if source_table is None:
        return None, None, metadata.get("message", "No BigQuery review source found.")

    client, _ = get_bigquery_client()
    actual_columns = metadata["columns"].get(source_table, [])
    columns = {str(column).lower() for column in actual_columns}
    category_column = next(
        (column for column in actual_columns if str(column).lower() == "permit_category"),
        "permit_category",
    )
    order_column = next(
        (column for column in actual_columns if str(column).lower() == "delay_rate_pct"),
        None,
    )
    order_sql = f"ORDER BY SAFE_CAST(`{order_column}` AS FLOAT64) DESC" if order_column else ""
    category_values = [str(category).strip().lower()]
    if str(category) == "Alterations/repairs":
        category_values.append("complex alterations/repairs")

    sql = f"""
        SELECT *
        FROM `{BQ_PROJECT}.{BQ_DATASET}.{source_table}`
        WHERE LOWER(CAST(`{category_column}` AS STRING)) IN UNNEST(@categories)
        {order_sql}
        LIMIT 100
    """
    try:
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ArrayQueryParameter(
                    "categories",
                    "STRING",
                    category_values,
                )
            ]
        )
        rows = client.query(sql, job_config=job_config).result()
        data = pd.DataFrame([dict(row) for row in rows])
        data.columns = [str(column).strip().lower() for column in data.columns]
        return data, source_table, metadata.get("message", "BigQuery connected")
    except Exception as error:
        return None, source_table, f"BigQuery review query failed: {error}"


st.markdown(
    """
    <style>
    #MainMenu, footer, header { visibility: hidden; }
    [data-testid="stAppViewContainer"] { background: #f4f7fb; }
    [data-testid="stSidebar"] { background: #102746; }
    [data-testid="stSidebar"] * { color: #eef5ff !important; }
    [data-testid="stSidebar"] button {
        background: transparent !important;
        border: 0 !important;
        color: #c5d1e2 !important;
        text-align: left !important;
        border-radius: 9px !important;
        margin: 2px 0 !important;
    }
    [data-testid="stSidebar"] button:hover {
        background: #24466d !important;
        color: white !important;
    }
    [data-testid="stSidebar"] button[kind="primary"] {
        background: #24466d !important;
        color: white !important;
    }
    .block-container { max-width: 1400px; padding-top: 2rem; }
    .hero {
        background: linear-gradient(135deg, #102746, #1f4d7a);
        color: white; padding: 2.2rem 2.5rem; border-radius: 22px;
        margin-bottom: 1.5rem;
    }
    .hero h1 { font-size: 3rem; margin: 0; }
    .hero p { color: #d9e8f7; font-size: 1.08rem; margin-top: .6rem; }
    .eyebrow { color: #67e8d5; text-transform: uppercase; letter-spacing: .12em;
        font-size: .78rem; font-weight: 700; }
    .card {
        background: white; border: 1px solid #dfe7f1; border-radius: 16px;
        padding: 1.25rem; margin-bottom: 1rem; box-shadow: 0 5px 18px rgba(16,39,70,.05);
    }
    .card h3 { color: #102746; margin-top: 0; }
    .project-banner { display:flex; justify-content:space-between; align-items:center; gap:20px;
        background:linear-gradient(110deg,#10233f,#1c4974); color:white; border-radius:17px;
        padding:25px 27px; margin-bottom:22px; }
    .project-banner h2 { color:white; margin:0 0 7px; font-size:1.45rem; }
    .project-banner p { margin:0; color:#bcd0e5; font-size:.9rem; }
    .project-right { text-align:right; }
    .project-right .small { color:#a9c1da; font-size:.75rem; margin-bottom:5px; }
    .risk-pill { display:inline-block; padding:8px 13px; border-radius:20px;
        background:#fff3d8; color:#9b6100; font-weight:800; font-size:.8rem; }
    .section-head { display:flex; justify-content:space-between; align-items:center; margin:27px 0 13px; }
    .section-head h2 { margin:0; color:#102746; }
    .metric-card { background:white; border:1px solid #e5eaf1; border-radius:15px;
        padding:20px; min-height:130px; box-shadow:0 8px 24px rgba(16,35,63,.08); }
    .metric-card.blue { border-top:4px solid #2477d4; }
    .metric-card.teal { border-top:4px solid #18a999; }
    .metric-card.orange { border-top:4px solid #f59e0b; }
    .metric-card.red { border-top:4px solid #d9534f; }
    .metric-label { color:#718096; font-size:.8rem; margin-bottom:12px; }
    .metric-value { color:#10233f; font-size:1.8rem; font-weight:800; letter-spacing:-.04em; }
    .metric-sub { color:#718096; font-size:.78rem; margin-top:8px; }
    .risk-card { border-left:4px solid #f59e0b; }
    .badge { display:inline-block; padding:5px 9px; border-radius:20px; font-size:.72rem; font-weight:700; }
    .badge.blue { background:#e8f2ff; color:#1e68bb; }
    .badge.orange { background:#fff3d8; color:#a86800; }
    .badge.green { background:#e7f7ef; color:#16734a; }
    .two-col { display:grid; grid-template-columns:1.1fr .9fr; gap:18px; }
    .timeline { display:flex; align-items:flex-start; gap:0; margin:20px 4px 5px; }
    .stage { flex:1; text-align:center; position:relative; }
    .stage:not(:last-child)::after { content:""; position:absolute; top:17px; left:58%; width:84%; height:3px; background:#cfe0f3; }
    .stage.done:not(:last-child)::after { background:#18a999; }
    .dot { width:34px; height:34px; margin:0 auto 9px; border-radius:50%; display:grid; place-items:center;
        background:#dfeaf6; color:#4d7196; position:relative; z-index:1; font-size:.8rem; font-weight:800; }
    .stage.done .dot { background:#d8f4ed; color:#12806e; }
    .stage.warn .dot { background:#fff0c9; color:#aa6a00; }
    .stage strong { font-size:.72rem; display:block; }
    .stage small { font-size:.65rem; color:#718096; display:block; margin-top:3px; }
    .alert { border:1px solid #f6d28a; background:#fff9eb; border-radius:12px; padding:14px 15px; display:flex; gap:12px; align-items:flex-start; }
    .alert-icon { width:25px; height:25px; border-radius:50%; background:#ffe5a8; color:#9a6200; display:grid; place-items:center; font-weight:800; flex:0 0 auto; }
    .alert strong { font-size:.82rem; }
    .alert p { font-size:.75rem; color:#7a6339; margin:4px 0 0; line-height:1.4; }
    .list-row { display:flex; justify-content:space-between; gap:15px; align-items:center; padding:12px 0; border-bottom:1px solid #e5eaf1; }
    .list-row:last-child { border-bottom:0; }
    .row-left { display:flex; align-items:center; gap:11px; }
    .row-icon { width:32px; height:32px; border-radius:9px; background:#edf4fb; color:#2872bd; display:grid; place-items:center; font-weight:800; font-size:.75rem; }
    .row-title { font-weight:700; font-size:.8rem; }
    .row-sub { font-size:.7rem; color:#718096; margin-top:3px; }
    .row-right { text-align:right; font-size:.75rem; }
    .row-right b { display:block; color:#10233f; }
    .row-right span { color:#718096; font-size:.7rem; }
    .source-strip { display:flex; gap:9px; flex-wrap:wrap; }
    .source { padding:8px 11px; border:1px solid #e5eaf1; border-radius:8px; color:#50657f; font-size:.7rem; background:#fbfcfe; }
    .source b { color:#10233f; }
    .internal-link { color:#1769aa; font-weight:700; text-decoration:none; }
    .internal-link:hover { text-decoration:underline; }
    .page-title { color:#102746; font-size:2rem; letter-spacing:-.04em; margin:0 0 5px; }
    .page-subtitle { color:#718096; font-size:.95rem; margin:0 0 22px; }
    .method-grid { display:grid; grid-template-columns:repeat(2,1fr); gap:18px; }
    .method-card { background:white; border:1px solid #e5eaf1; border-radius:15px; padding:20px; box-shadow:0 8px 24px rgba(16,35,63,.06); }
    .method-card h3 { margin:10px 0 6px; }
    .signal { background: #fff5df; border-left: 5px solid #f2a93b;
        padding: 1rem; border-radius: 10px; margin: .45rem 0; }
    .good { background: #e9f8f1; border-left: 5px solid #22a884;
        padding: 1rem; border-radius: 10px; margin: .45rem 0; }
    .muted { color: #66788a; font-size: .88rem; }
    .route { color: #1769aa; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)


def find_file(names):
    for folder in (EXTRACTS, PROCESSED):
        for name in names:
            path = folder / name
            if path.exists():
                return path
    return None


@st.cache_data
def load_bottlenecks():
    path = find_file([
        "dashboard_review_bottlenecks.csv",
        "dashboard_delay_risk_stable.csv",
        "dashboard_delay_risk.csv",
    ])
    if path is None:
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


@st.cache_data(ttl=86400)
def zip_rent(zip_code):
    match = re.search(r"\b(\d{5})\b", str(zip_code or ""))
    if not match:
        return None
    try:
        response = requests.get(
            "https://api.census.gov/data/2024/acs/acs5",
            params={
                "get": "NAME,B25064_001E",
                "for": f"zip code tabulation area:{match.group(1)}",
            },
            timeout=8,
        )
        response.raise_for_status()
        rows = response.json()
        value = pd.to_numeric(rows[1][1], errors="coerce")
        return float(value) if pd.notna(value) else None
    except Exception:
        return None


def scope_flags(scope):
    return {
        "has_adu_description": int(scope["ADU"]),
        "has_structural_work": int(scope["structural"]),
        "has_foundation_work": int(scope["foundation"]),
        "has_addition_work": int(scope["addition"]),
        "has_fire_work": int(scope["fire"]),
        "has_change_of_use": int(scope["change_of_use"]),
        "has_demolition_work": int(scope["demolition"]),
        "has_electrical_work": int(scope["electrical"]),
        "has_plumbing_work": int(scope["plumbing"]),
        "has_mechanical_work": int(scope["mechanical"]),
        "has_roofing_work": int(scope["roofing"]),
    }


def planning_reasons(scope):
    reasons = []
    checks = [
        ("ADU", "The project includes an ADU."),
        ("addition", "The project includes an addition or expansion."),
        ("change_of_use", "The project may change the use of the property."),
        ("new_construction", "The project involves new construction."),
        ("demolition", "The project includes demolition."),
        ("stories", "The project may affect building height or stories."),
        ("units", "The project may affect the number of dwelling units."),
        ("sign", "Exterior signs may require additional review."),
    ]
    for key, reason in checks:
        if scope.get(key):
            reasons.append(reason)
    return reasons


def otc_scope_warning(category, scope, description=""):
    """Flag OTC predictions that deserve explicit user confirmation."""
    if str(category) != "Over-the-counter":
        return None

    text = str(description or "").lower()
    complex_scope = []
    for key, label in [
        ("structural", "structural work"),
        ("foundation", "foundation work"),
        ("addition", "an addition or expansion"),
        ("change_of_use", "a change of use"),
        ("demolition", "demolition"),
        ("fire", "fire-related work"),
        ("electrical", "electrical work"),
        ("mechanical", "mechanical work"),
    ]:
        if scope.get(key):
            complex_scope.append(label)

    commercial_ti = any(
        phrase in text
        for phrase in [
            "commercial tenant improvement",
            "tenant improvement",
            "commercial remodel",
            "commercial renovation",
        ]
    )

    if commercial_ti:
        scope_text = f" with {', '.join(complex_scope)}" if complex_scope else ""
        return (
            "The description produced an OTC signal, but it also mentions a commercial or tenant-improvement scope"
            f"{scope_text}. "
            "Confirm or correct the category before relying on the rapid pathway."
        )
    if len(complex_scope) >= 2:
        return (
            "The description produced an OTC signal, but the selected scope includes "
            f"{', '.join(complex_scope)}. Confirm OTC eligibility with DBI before filing."
        )
    return None


def checklist(category, scope):
    items = [
        "Confirm the property address and ownership information.",
        "Prepare a clear project description.",
        "Collect existing-condition photographs.",
        "Prepare plans or drawings describing the proposed work.",
        "Confirm whether additional agency review applies.",
    ]
    if category != "Over-the-counter":
        items.append("Allow time for initial review and possible resubmission.")
    if scope["structural"] or scope["foundation"]:
        items.append("Prepare structural plans or calculations if required.")
    if scope["ADU"]:
        items.append("Review ADU-specific Planning and building requirements.")
    if scope["addition"]:
        items.append("Include existing and proposed floor plans and elevations.")
    if scope["change_of_use"]:
        items.append("Confirm zoning and proposed-use requirements before submitting.")
    if scope["fire"]:
        items.append("Check whether Fire Department review is required.")
    if scope["electrical"]:
        items.append("Prepare electrical scope information.")
    if scope["plumbing"]:
        items.append("Prepare plumbing scope information.")
    if scope["mechanical"]:
        items.append("Prepare mechanical or HVAC scope information.")
    if scope["roofing"]:
        items.append("Prepare roofing scope and roof-plan information.")
    if scope["sign"]:
        items.append("Confirm sign, exterior appearance, and location requirements.")
    return items


def risk_signals(category, scope, high_delay):
    signals = []
    if category != "Over-the-counter":
        signals.append("This project follows a formal non-OTC pathway with a longer historical processing tail.")
    complexity = sum(bool(v) for k, v in scope.items() if k not in {"stories", "units"})
    if complexity >= 3:
        signals.append("Several scope indicators suggest possible multi-department review.")
    if high_delay is not None and high_delay > 120:
        signals.append("The higher-delay scenario is substantial, so schedule uncertainty matters.")
    if scope["change_of_use"]:
        signals.append("A change of use can introduce additional planning or code questions.")
    if scope["structural"] or scope["foundation"]:
        signals.append("Structural work may require more detailed plans and technical review.")
    return signals or ["No major delay signals were selected from the current project information."]


def process_steps(category):
    if category == "Over-the-counter":
        return [
            ("1", "Application preparation", "Confirm scope, plans, and supporting documents."),
            ("2", "Rapid permitting station", "The project is reviewed through the OTC pathway when eligible."),
            ("3", "Corrections if needed", "Respond to immediate questions or missing information."),
            ("4", "Payment and issuance", "Complete required payments and receive the permit when approved."),
            ("5", "Inspections", "Schedule inspections after work begins, if required."),
        ]
    return [
        ("1", "Completeness check", "Confirm forms, plans, and supporting documents are present."),
        ("2", "Planning screening", "Check zoning, use, site, and project considerations."),
        ("3", "Initial review", "Multiple departments may review the submitted project."),
        ("4", "Applicant response", "Respond to comments and submit revisions if needed."),
        ("5", "Recheck / resubmission", "Departments review the updated information."),
        ("6", "Issuance", "The permit is issued after required reviews and payments."),
    ]


def estimate_labels(result):
    """Return display labels that match the actual model output semantics."""
    if result.get("bucket"):
        bucket = str(result.get("bucket"))
        interpretations = {
            "Same day": (
                "Rapid pathway signal",
                "Usually consistent with the rapid OTC pathway",
            ),
            "1-30 days": (
                "Short review window",
                "Plan for a non-same-day review window",
            ),
            "31+ days": (
                "Higher-delay signal",
                "Confirm the scope and allow extra time",
            ),
        }
        interpretation, interpretation_sub = interpretations.get(
            bucket,
            ("Confirm pathway", "Review the scope and current DBI requirements"),
        )
        return {
            "mode": "OTC pathway estimate",
            "typical_label": "Expected OTC timing",
            "typical_value": bucket,
            "typical_sub": "Historical timing category, not an exact day count",
            "p90_label": "Planning interpretation",
            "p90_value": interpretation,
            "p90_sub": interpretation_sub,
            "band": bucket,
            "explanation": "OTC timing is shown as a category rather than an exact day estimate because eligible OTC permits use a rapid, station-based process.",
        }

    p50 = result.get("estimated_days")
    p90 = result.get("higher_delay_days")
    p50_text = f"{float(p50):,.0f} days" if p50 is not None else "Not available"
    p90_text = f"{float(p90):,.0f} days" if p90 is not None else "Not available"
    band = f"{p50_text} → {p90_text}" if p50 is not None and p90 is not None else "Not available"
    return {
        "mode": "Historical route-specific estimate",
        "typical_label": "Typical estimate (P50 / median)",
        "typical_value": p50_text,
        "typical_sub": "Half of comparable outcomes were faster and half slower",
        "p90_label": "Higher-delay estimate (P90)",
        "p90_value": p90_text,
        "p90_sub": "Modelled higher-delay planning scenario",
        "band": band,
        "explanation": "P50 is the typical historical estimate. P90 is the higher-delay planning scenario; it is not a guaranteed deadline.",
    }


def planning_screen(category, scope):
    """Provide a cautious planning screen, not a legal determination."""
    reasons = planning_reasons(scope)
    if category == "Over-the-counter":
        title = "Confirm OTC eligibility and planning triggers"
    elif reasons:
        title = "Planning review may be needed"
    else:
        title = "No planning trigger selected in the intake"
    return title, reasons or [
        "The current intake did not select a common planning trigger.",
        "Confirm zoning, use, site, and project-specific requirements with San Francisco Planning.",
    ]


def role_guidance(user_type, category, scope):
    guidance = {
        "Homeowner / property owner": [
            "Confirm the property address, ownership information, and required owner disclosure materials.",
            "Keep a complete set of plans, existing-condition photographs, and a clear scope description.",
            "After issuance, track required inspections and keep the permit active while work progresses.",
        ],
        "Contractor": [
            "Confirm the responsible contractor is licensed and registered for the submission route being used.",
            "Coordinate building and trade permits with licensed subcontractors when electrical, plumbing, or mechanical work is included.",
            "Keep the application number available for status checks, payments, and inspection scheduling.",
        ],
        "Architect / design professional": [
            "Coordinate the plan set, scope narrative, code assumptions, and agency referrals before submission.",
            "Resolve known code or routing questions early; a directed pre-application discussion may be appropriate for specific issues.",
            "Track comments and revisions across departments so the response is complete at recheck.",
        ],
        "Business owner": [
            "Confirm the proposed use and zoning requirements before committing to the project scope.",
            "Check whether building, fire, accessibility, or trade permits are needed in addition to the primary permit.",
            "Keep the permit and inspection schedule aligned with the planned opening or occupancy date.",
        ],
        "Developer / owner representative": [
            "Build a permit roadmap that separates planning, site, building, trade, and post-issuance requirements.",
            "Track agency routing, addenda, corrections, and dependencies across the full project team.",
            "Use the model outputs for schedule planning, not as a substitute for the City's current routing determination.",
        ],
    }
    output = list(guidance.get(user_type, guidance["Homeowner / property owner"]))
    if scope.get("ADU"):
        output.append("For an ADU, confirm the Planning and DBI requirements for the specific property and proposed unit.")
    if category == "Over-the-counter":
        output.append("Confirm the project remains eligible for OTC processing; plans, building type, complaints, and scope can change the route.")
    return output


def likely_requirements(category, scope):
    """Return cautious, user-facing permit/review possibilities."""
    requirements = []
    if category == "Over-the-counter":
        requirements.append(("OTC building permit", "Likely only if the project remains eligible for the rapid OTC pathway."))
    else:
        requirements.append(("Building permit with formal review", "The selected route uses a non-OTC processing model."))
    if planning_reasons(scope):
        requirements.append(("Planning or zoning review", "The intake includes a project feature that may trigger planning review."))
    if scope.get("electrical"):
        requirements.append(("Electrical permit or review", "Electrical work was selected."))
    if scope.get("plumbing") or scope.get("mechanical"):
        requirements.append(("Plumbing/mechanical permit or review", "Plumbing or mechanical work was selected."))
    if scope.get("fire"):
        requirements.append(("Fire review", "Fire-related work was selected."))
    if scope.get("sign"):
        requirements.append(("Sign or exterior-work review", "Exterior sign work was selected."))
    return requirements


def filing_links(category, scope):
    links = [
        ("Permit application timeline", "https://www.sf.gov/permit-application-timelines-expiration-and-extensions"),
        ("Department of Building Inspection", "https://www.sf.gov/departments--department-building-inspection"),
        ("San Francisco Planning Department", "https://www.sf.gov/departments--planning-department"),
        ("SF Permit Center", "https://www.sf.gov/departments--permit-center"),
    ]
    if scope.get("plumbing") or scope.get("mechanical") or scope.get("ADU"):
        links.append(("Kitchen/bath and trade permit guidance", "https://www.sf.gov/apply-kitchen-or-bath-remodel-permit"))
    if category == "Over-the-counter":
        links.append(("OTC eligibility should be confirmed with DBI", "https://www.sf.gov/departments--department-building-inspection"))
    return links


def historical_department_display(category):
    """Use observed review data when available; never invent a department count."""
    if str(category) == "Over-the-counter":
        return "Formal benchmark not applicable"
    table, _, _ = review_evidence_for_category(category)
    if table is None or not {"permit_category", "department"}.issubset(table.columns):
        return "See historical evidence"
    count = table["department"].dropna().astype(str).nunique()
    return str(count) if count else "See historical evidence"


def build_project_summary(result, user_type, address, estimated_cost, scope):
    category = str(result.get("category") or "Unknown")
    estimate = estimate_labels(result)
    requirements = likely_requirements(category, scope)
    checklist_items = checklist(category, scope)
    role_items = role_guidance(user_type, category, scope)
    inspection_plan = likely_inspection_steps(category, scope, inspection_history_summary())

    if category == "Over-the-counter":
        review_evidence = (
            "Formal department benchmark not applicable to the rapid OTC route; "
            "trade reviews may still apply based on scope."
        )
    else:
        review_evidence = (
            f"Historical departments: {historical_department_display(category)}"
        )

    inspection_summary = "; ".join(
        item[1] for item in inspection_plan[:4]
    )
    if result.get("bucket"):
        financial_summary = (
            "OTC timing is categorical; use the Financial impact page to enter a daily cost and a what-if budget."
        )
    else:
        financial_summary = (
            "Use the Financial impact page to apply your own daily delay cost to the modelled range."
        )

    lines = [
        "PermitPulse — Project readiness summary",
        "=" * 42,
        f"Project description: {st.session_state.get('description', '')}",
        f"Address / ZIP: {address or 'Not provided'}",
        f"User type: {user_type}",
        f"Category used for analysis: {category}",
        "",
        "TIMELINE",
        f"Typical estimate: {estimate['typical_value']}",
        f"Planning interpretation: {estimate['p90_value']}",
        f"Planning signal: {estimate['band']}",
        f"Interpretation: {estimate['explanation']}",
        "",
        "POSSIBLE PERMITS / REVIEWS",
    ]
    lines.extend(f"- {title}: {detail}" for title, detail in requirements)
    lines.extend([
        "",
        "PREPARATION CHECKLIST",
    ])
    lines.extend(f"- {item}" for item in checklist_items)
    lines.extend([
        "",
        f"ROLE-SPECIFIC GUIDANCE ({user_type.upper()})",
    ])
    lines.extend(f"- {item}" for item in role_items)
    lines.extend([
        "",
        "REVIEW EVIDENCE",
        review_evidence,
        "Review patterns are historical evidence, not a guarantee for a future permit.",
        "",
        "INSPECTIONS",
        f"Likely inspection steps based on the selected scope: {inspection_summary}.",
        "Inspection steps are scope-based planning guidance; confirm requirements and scheduling with DBI.",
        "",
        "FINANCIAL IMPACT",
        f"Estimated project value entered: ${float(estimated_cost or 0):,.0f}",
        financial_summary,
        "Permit fees are not estimated; verify the current official fee schedules.",
        "",
        "LIMITATION",
        "PermitPulse provides historical and model-based planning guidance. Confirm current requirements, forms, fees, routing, and permit decisions with San Francisco.",
    ])
    return "\n".join(lines)


def show_financial_impact(user_type, address, estimated_cost, result):
    st.subheader("Permit fees and project planning")
    st.caption(
        "Use this page to understand what may affect official fees. Optional delay-cost planning is shown only when a numeric timeline is available."
    )

    category = str(result.get("category") or "this project")
    valuation_text = (
        f"${float(estimated_cost):,.0f}"
        if float(estimated_cost or 0) > 0
        else "not entered"
    )

    st.markdown(
        f'<div class="card"><div class="eyebrow">Permit fee overview</div>'
        f'<h3>Fees depend on scope and project value</h3>'
        f'<p class="muted">For a {escape(category)} project, the final amount depends on the work scope and the City-assigned construction valuation. DBI building fees generally include plan review and permit issuance. Planning, trade, impact, back-check, or inspection charges may be separate.</p>'
        f'<div class="two-col"><div><b>Project value entered</b><br><span class="muted">{valuation_text}</span></div>'
        f'<div><b>Verify before filing</b><br><span class="muted">Current DBI, Planning, and trade-fee schedules</span></div></div>'
        f'<p style="margin-top:14px"><a href="https://www.sf.gov/departments--department-building-inspection" target="_blank">Open official DBI information →</a></p>'
        f'<p class="muted" style="font-size:.78rem">PermitPulse does not invent an official total because the City may apply additional charges based on the final scope, valuation, review path, and current fee schedule.</p></div>',
        unsafe_allow_html=True,
    )

    bucket = result.get("bucket")
    typical = result.get("estimated_days")
    high = result.get("higher_delay_days")

    if bucket:
        st.markdown('<div class="section-head"><h2>Schedule-cost estimate</h2></div>', unsafe_allow_html=True)
        st.info(
            f"This project received the OTC timing category **{bucket}**, not an exact number of days. "
            "Because there is no numeric forecast, PermitPulse does not create a dollar delay estimate for this project. "
            "Use the official fee information above and confirm the current OTC requirements with DBI."
        )
        return

    st.markdown('<div class="section-head"><h2>Optional: estimate your own delay cost</h2></div>', unsafe_allow_html=True)
    st.caption("This is a what-if calculation using your own daily cost; it is not a permit-fee estimate.")

    if "Homeowner" in user_type or "property owner" in user_type:
        cost_label = "Your temporary-housing or other delay cost per day ($)"
        cost_help = "Enter the amount you would actually lose or spend for each day of permit delay."
    elif user_type == "Contractor":
        cost_label = "Your labor, overhead, or carrying cost per day ($)"
        cost_help = "Use your own project-specific daily cost instead of a generic percentage assumption."
    else:
        cost_label = "Your estimated cost per day of delay ($)"
        cost_help = "Use the daily cost that matters for this project."

    daily_cost = st.number_input(
        cost_label,
        min_value=0.0,
        value=0.0,
        step=50.0,
        help=cost_help,
        key="delay_cost_per_day",
    )

    if typical is None or high is None:
        st.info("A numeric processing range is not available for this route.")
        return

    if daily_cost <= 0:
        st.info(
            "Enter a daily cost above to translate the modelled processing range into your own financial exposure."
        )
        return

    values = [daily_cost * float(typical), daily_cost * float(high), daily_cost * max(0, float(high) - float(typical))]
    a, b, c = st.columns(3)
    a.metric("Typical-range exposure", f"${values[0]:,.0f}")
    b.metric("Higher-delay exposure", f"${values[1]:,.0f}")
    c.metric("Extra exposure", f"${values[2]:,.0f}")
    st.caption(
        f"Based on ${daily_cost:,.0f} per day × the model's {float(typical):,.0f}- to {float(high):,.0f}-day planning range."
    )


@st.cache_data
def load_review_table():
    for name in [
        "dashboard_review_bottlenecks.csv",
        "dashboard_delay_risk_stable.csv",
        "dashboard_delay_risk.csv",
    ]:
        for folder in [EXTRACTS, PROCESSED]:
            path = folder / name
            if path.exists():
                try:
                    return pd.read_csv(path)
                except Exception:
                    return None
    return None


review_table = load_review_table()


def review_evidence_for_category(category):
    """Prefer BigQuery evidence, then use the frozen local extract transparently."""
    bq_data, bq_source, bq_message = query_bigquery_review_evidence(category)
    if bq_data is not None and not bq_data.empty:
        return bq_data, f"BigQuery: {bq_source}", bq_message

    if review_table is not None and {"permit_category", "department"}.issubset(review_table.columns):
        category_values = [str(category).strip().lower()]
        if str(category) == "Alterations/repairs":
            category_values.append("complex alterations/repairs")
        local_data = review_table[
            review_table["permit_category"].astype(str).str.strip().str.lower().isin(category_values)
        ].copy()
        if not local_data.empty:
            return local_data, "Local frozen review extract", bq_message

    return None, "Unavailable", bq_message


@st.cache_data
def load_inspection_table():
    path = find_file([
        "fact_inspection_cloud.csv",
        "dashboard_inspections.csv",
        "sf_inspections.csv",
        "inspection_extract.csv",
    ])
    if path is None:
        return None
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception:
        return None


def inspection_history_summary():
    data = load_inspection_table()
    if data is None or data.empty:
        return None

    normalized = {str(column).strip().lower(): column for column in data.columns}
    type_column = next(
        (
            normalized[name]
            for name in [
                "inspection_type",
                "inspection_description",
                "inspection_code",
                "description",
                "type",
            ]
            if name in normalized
        ),
        None,
    )
    if type_column is None:
        return {"rows": len(data), "types": [], "source": "Inspection records loaded; type field unavailable."}

    values = (
        data[type_column]
        .dropna()
        .astype(str)
        .str.strip()
    )
    values = values[values.ne("")]
    counts = values.value_counts().head(5)
    all_counts = values.value_counts()
    return {
        "rows": len(data),
        "types": [(str(index), int(value)) for index, value in counts.items()],
        "counts": {str(index).upper(): int(value) for index, value in all_counts.items()},
        "source": "Historical inspection records",
    }


def _inspection_history_match(history, terms):
    """Find a rough historical count for a user-facing inspection step."""
    if not history:
        return None
    counts = history.get("counts", {})
    total = 0
    for name, count in counts.items():
        normalized = re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip()
        if any(term in normalized for term in terms):
            total += int(count)
    return total or None


def likely_inspection_steps(category, scope, history=None):
    """Turn project scope into an actionable inspection checklist.

    Historical inspection descriptions are used only as supporting context;
    they are not treated as a prediction for a specific permit.
    """
    steps = []

    def add_step(label, reason, terms):
        count = _inspection_history_match(history, terms)
        evidence = f"Historical context: {count:,} matching records" if count else "Scope-based reminder; verify with DBI"
        steps.append((label, reason, evidence))

    if scope.get("foundation") or scope.get("structural"):
        add_step(
            "Foundation / reinforcing steel",
            "May apply when structural or foundation work must be inspected before it is covered.",
            ["reinforcing steel", "foundation", "footing"],
        )
    if scope.get("structural") or scope.get("ADU") or scope.get("addition"):
        add_step(
            "Rough frame",
            "May apply before framing is covered on structural, ADU, or addition work.",
            ["rough frame", "framing"],
        )
        add_step(
            "Cover / sheetrock",
            "May apply before walls or other inspected work are closed up.",
            ["sheetrock", "ok to cover", "cover"],
        )
    if scope.get("electrical"):
        add_step(
            "Electrical inspection",
            "Electrical work may require a trade inspection before it is covered or energized.",
            ["electrical", "rough electric"],
        )
    if scope.get("plumbing"):
        add_step(
            "Plumbing inspection",
            "Plumbing work may require a trade inspection before fixtures or walls are closed.",
            ["plumbing", "rough plumbing"],
        )
    if scope.get("mechanical"):
        add_step(
            "Mechanical / HVAC inspection",
            "Mechanical work may require a trade inspection for equipment, ducts, or connections.",
            ["mechanical", "hvac"],
        )

    add_step(
        "Final inspection",
        "A final inspection is commonly needed after permitted work is complete.",
        ["final inspect", "final inspection", "apprvd"],
    )
    return steps


def demo_project():
    description = (
        "Convert my garage into an ADU and relocate the kitchen and plumbing."
    )
    inputs = {
        "description": description,
        "zipcode": "94110",
        "estimated_cost": 125000.0,
        "plansets": 1,
        "existing_stories": 1,
        "proposed_stories": 1,
        "existing_units": 1,
        "proposed_units": 1,
        "adu": "Yes",
        "has_adu_description": 1,
        "has_structural_work": 0,
        "has_foundation_work": 0,
        "has_addition_work": 0,
        "has_fire_work": 0,
        "has_change_of_use": 0,
        "has_demolition_work": 0,
        "has_electrical_work": 0,
        "has_plumbing_work": 1,
        "has_mechanical_work": 0,
        "has_roofing_work": 0,
    }
    return description, inputs, predict_project(description, inputs)


def score_with_category_override(description, inputs, category):
    """Try to honor a user correction without silently changing only the label."""
    override_inputs = dict(inputs)
    override_inputs["permit_category"] = category
    override_inputs["category_override"] = category

    try:
        result = predict_project(
            description,
            override_inputs,
            category_override=category,
        )
    except TypeError:
        result = predict_project(description, override_inputs)

    applied = str(result.get("category")) == str(category)
    return result, applied


with st.sidebar:
    st.markdown("# 🏗️ PermitPulse")
    st.caption("AI permit pathway and delay intelligence")
    if "page" not in st.session_state:
        st.session_state.page = "Overview"

    st.markdown("**WORKSPACE**")

    workspace_items = [
        ("▦", "Overview"),
        ("＋", "New project"),
        ("◷", "Timeline & risk"),
        ("☷", "Review stages"),
        ("☑", "Preparation & filing"),
        ("✓", "Inspections"),
    ]
    project_items = [
        ("$", "Financial impact"),
        ("ⓘ", "Sources & method"),
    ]

    for icon, label in workspace_items:
        if st.button(
            f"{icon}  {label}",
            key=f"nav_{label}",
            use_container_width=True,
            type="primary" if st.session_state.page == label else "secondary",
        ):
            st.session_state.page = label
            try:
                st.query_params.clear()
            except Exception:
                pass
            st.rerun()
    st.markdown("**PROJECT**")
    for icon, label in project_items:
        if st.button(
            f"{icon}  {label}",
            key=f"nav_{label}",
            use_container_width=True,
            type="primary" if st.session_state.page == label else "secondary",
        ):
            st.session_state.page = label
            try:
                st.query_params.clear()
            except Exception:
                pass
            st.rerun()
    st.divider()
    st.markdown(
        '<div style="background:#183354;border:1px solid #315276;border-radius:12px;'
        'padding:12px;color:#c8d6e8;font-size:.76rem;line-height:1.45">'
        '<span style="color:#7ee4d6;font-weight:700">● Data connected</span><br>'
        'San Francisco permit records<br>2005–2024 analysis period</div>',
        unsafe_allow_html=True,
    )


try:
    requested_page = st.query_params.get("page")
except Exception:
    requested_page = None

valid_pages = {
    "Overview",
    "New project",
    "Timeline & risk",
    "Review stages",
    "Preparation & filing",
    "Inspections",
    "Financial impact",
    "Sources & method",
}
if requested_page in valid_pages:
    st.session_state.page = requested_page

page = st.session_state.page

st.markdown(
    f'<div style="background:white;border-bottom:1px solid #dfe7f1;padding:10px 18px;'
    f'margin:-2rem -2rem 1.5rem;font-size:.85rem;color:#718096">'
    f'PermitPulse AI <span style="color:#b8c2ce">/</span> '
    f'<b style="color:#1d2a3a">{escape(page)}</b>'
    f'<span style="float:right;background:#e7f7ef;color:#198754;border-radius:20px;padding:6px 10px">'
    f'● Prototype mode</span></div>',
    unsafe_allow_html=True,
)


if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
    st.session_state.project_inputs = {}
    st.session_state.scope = {
        "structural": False,
        "foundation": False,
        "addition": False,
        "ADU": True,
        "change_of_use": False,
        "demolition": False,
        "fire": False,
        "electrical": False,
        "plumbing": True,
        "mechanical": False,
        "roofing": False,
        "sign": False,
        "stories": False,
        "units": False,
    }
    st.session_state.user_type = "Homeowner / property owner"
    st.session_state.address = ""
    st.session_state.description = ""
    st.session_state.estimated_cost = 0.0


if page == "Overview":
    result = st.session_state.analysis_result
    if result is None:
        st.markdown(
            '<div class="hero"><div class="eyebrow">Permit intelligence for San Francisco</div>'
            '<h1>PermitPulse</h1>'
            '<p>Understand your likely permit pathway, processing timeline, review risks, preparation needs, and inspections before you submit.</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="page-title">Understand what to expect before you apply</div><div class="page-subtitle">PermitPulse turns a plain-English project idea into a practical preparation plan.</div>', unsafe_allow_html=True)
        st.markdown(
            '<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:18px">'
            '<div class="metric-card blue"><div class="metric-label">01 · Understand</div><div class="metric-value" style="font-size:1.2rem">Describe the work</div><div class="metric-sub">Use normal project language</div></div>'
            '<div class="metric-card teal"><div class="metric-label">02 · Predict</div><div class="metric-value" style="font-size:1.2rem">See your route</div><div class="metric-sub">Category and processing model</div></div>'
            '<div class="metric-card orange"><div class="metric-label">03 · Prepare</div><div class="metric-value" style="font-size:1.2rem">Know what to gather</div><div class="metric-sub">Role and scope checklist</div></div>'
            '<div class="metric-card red"><div class="metric-label">04 · Continue</div><div class="metric-value" style="font-size:1.2rem">Plan inspections</div><div class="metric-sub">From filing through closeout</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="two-col" style="margin-top:24px"><div class="card"><div class="eyebrow">What you will receive</div>'
            '<h2>A project-specific permit plan</h2><p class="muted">A likely category, possible Planning/DBI/trade reviews, a route-specific timeline, historical bottlenecks, documents to prepare, official filing links, financial scenarios, and inspection guidance.</p></div>'
            '<div class="card"><div class="eyebrow">Important</div><h2>Planning guidance—not a City determination</h2><p class="muted">The app uses historical records and official resources. Confirm the final permit pathway, fees, forms, and requirements with San Francisco.</p></div></div>',
            unsafe_allow_html=True,
        )
        start_col, demo_col = st.columns([1, 1])
        with start_col:
            if st.button("＋ Start my project", type="primary", use_container_width=True):
                st.session_state.page = "New project"
                st.rerun()
        with demo_col:
            if st.button("View ADU demo", use_container_width=True):
                demo_description, demo_inputs, demo_result = demo_project()
                st.session_state.analysis_result = demo_result
                st.session_state.project_inputs = demo_inputs
                st.session_state.scope = {
                    "structural": False, "foundation": False, "addition": False, "ADU": True,
                    "change_of_use": False, "demolition": False, "fire": False, "electrical": False,
                    "plumbing": True, "mechanical": False, "roofing": False, "sign": False,
                    "stories": False, "units": True,
                }
                st.session_state.user_type = "Homeowner / property owner"
                st.session_state.address = "94110"
                st.session_state.description = demo_description
                st.session_state.estimated_cost = 125000.0
                st.rerun()
    else:
        category = str(result.get("category") or "Unknown")
        category_label = "ADU / Alteration" if category == "Alterations/repairs" and st.session_state.scope.get("ADU") else category
        category_label = "Over-the-counter" if category == "Over-the-counter" else category_label
        address = str(st.session_state.get("address") or "").strip()
        location_text = (
            f"{address} · San Francisco"
            if address and address.lower() != "san francisco"
            else "Address not provided · San Francisco"
        )
        units = st.session_state.project_inputs.get("proposed_units") or 0
        unit_text = f"{int(units)} proposed unit" if float(units) == 1 else f"{int(units)} proposed units"
        estimate = estimate_labels(result)
        band_label = "OTC timing category" if result.get("bucket") else "P50–P90 planning band"
        departments = (
            "Trade reviews vary"
            if category == "Over-the-counter"
            else historical_department_display(category)
        )
        otc_warning = otc_scope_warning(
            category,
            st.session_state.scope,
            st.session_state.get("description", ""),
        )
        if category == "Over-the-counter":
            risk_label = "Confirm OTC" if otc_warning else "OTC signal"
            risk_bottleneck = "Confirm eligibility"
            bottleneck_sub = "A rapid pathway signal, not a City determination"
            typical_value = estimate["typical_value"]
            typical_sub = estimate["typical_sub"]
            high_value = estimate["p90_value"]
            high_sub = estimate["p90_sub"]
            steps = "1–3"
            middle_stage = "Rapid review"
            middle_sub = "OTC station"
        else:
            risk_label = "Formal review"
            risk_bottleneck = "Plan review"
            bottleneck_sub = "Historically associated with longer reviews"
            typical_value = estimate["typical_value"]
            typical_sub = estimate["typical_sub"]
            high_value = estimate["p90_value"]
            high_sub = estimate["p90_sub"]
            steps = "3–5"
            middle_stage = "Plan review"
            middle_sub = "Potential hold"

        confidence = result.get("confidence")
        confidence_text = f"AI confidence: {float(confidence):.0%}" if confidence is not None else "Route-specific model"
        description = escape(str(st.session_state.get("description") or "Project description not entered"))

        st.markdown(
            f'<div class="project-banner"><div><div class="eyebrow" style="color:#7ee4d6">Current project</div>'
            f'<h2>{escape(description[:62])}{"…" if len(description) > 62 else ""}</h2>'
            f'<p>{escape(location_text)} · {unit_text}</p></div>'
            f'<div class="project-right"><div class="small">Preliminary pathway signal</div>'
            f'<div class="risk-pill">{risk_label}</div></div></div>',
            unsafe_allow_html=True,
        )

        category_options = [
            "Over-the-counter",
            "Alterations/repairs",
            "Demolition",
            "New construction",
            "Signs",
            "Other",
        ]
        selected_category = st.selectbox(
            "Confirm or correct the project category",
            category_options,
            index=category_options.index(category) if category in category_options else 0,
            help="A correction must be recalculated before it changes the processing pathway.",
        )
        if selected_category != category:
            st.warning("The category was changed. Recalculate before using the timeline or checklist.")
            if st.button("Recalculate using corrected category", type="primary"):
                try:
                    corrected_result, override_applied = score_with_category_override(
                        st.session_state.description,
                        st.session_state.project_inputs,
                        selected_category,
                    )
                    if not override_applied:
                        st.error("The current model router did not accept the category correction. The original model result was kept.")
                    else:
                        st.session_state.analysis_result = corrected_result
                        st.success("Category corrected and pathway recalculated.")
                        st.rerun()
                except Exception as error:
                    st.error("The corrected category could not be rescored.")
                    st.exception(error)

        left, right = st.columns([3, 1])
        with left:
            st.markdown('<div class="page-title">Before you file</div><div class="page-subtitle">A quick view of what the historical data suggests for this project.</div>', unsafe_allow_html=True)
        with right:
            if st.button("＋ Start new analysis", type="primary", use_container_width=True):
                st.session_state.page = "New project"
                st.rerun()

        st.markdown(
            f'<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:18px">'
            f'<div class="metric-card blue"><div class="metric-label">Likely permit category</div>'
            f'<div class="metric-value" style="font-size:1.35rem">{escape(category_label)}</div>'
            f'<div class="metric-sub"><span class="badge blue">{escape(confidence_text)}</span></div></div>'
            f'<div class="metric-card teal"><div class="metric-label">{escape(estimate["typical_label"])}</div>'
            f'<div class="metric-value">{escape(typical_value)}</div><div class="metric-sub">{escape(typical_sub)}</div></div>'
            f'<div class="metric-card orange"><div class="metric-label">{escape(estimate["p90_label"])}</div>'
            f'<div class="metric-value">{escape(high_value)}</div><div class="metric-sub">{escape(high_sub)}</div></div>'
            f'<div class="metric-card red"><div class="metric-label">Potential bottleneck</div>'
            f'<div class="metric-value" style="font-size:1.35rem">{escape(risk_bottleneck)}</div><div class="metric-sub">{escape(bottleneck_sub)}</div></div></div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="card" style="margin-top:18px;background:#edf8f7;border-color:#c6ece6">'
            f'<div class="eyebrow" style="color:#137c70">How to read the estimate</div>'
            f'<h3>{escape(estimate["band"])} planning signal</h3>'
            f'<p class="muted">{escape(estimate["explanation"])}</p></div>',
            unsafe_allow_html=True,
        )
        if otc_warning:
            st.warning(otc_warning)

        review_head_left, review_head_right = st.columns([3, 1])
        with review_head_left:
            st.markdown('<div class="section-head"><h2>Where might delays happen?</h2></div>', unsafe_allow_html=True)
        with review_head_right:
            if st.button("See review details →", key="overview_review_details", use_container_width=True):
                st.session_state.page = "Review stages"
                st.rerun()
        if category == "Over-the-counter":
            stages = [
                ("✓", "Application", "Prepared", "done"),
                ("✓", "Intake", "Scope check", "done"),
                ("!", "Rapid review", "Eligibility", "warn"),
                ("4", "Corrections", "If needed", ""),
                ("5", "Issuance", "Permit issued", ""),
            ]
        else:
            stages = [
                ("✓", "Application", "Prepared", "done"),
                ("✓", "Intake", "Initial check", "done"),
                ("!", middle_stage, middle_sub, "warn"),
                ("4", "Corrections", "If needed", ""),
                ("5", "Issuance", "Permit issued", ""),
            ]
        stage_html = "".join(
            f'<div class="stage {state}"><div class="dot">{dot}</div><strong>{title}</strong><small>{sub}</small></div>'
            for dot, title, sub, state in stages
        )
        workflow_col, interpretation_col = st.columns([1.1, .9])
        with workflow_col:
            st.markdown(
                f'<div class="card"><div class="eyebrow">Typical permit path</div>'
                f'<div class="timeline">{stage_html}</div>'
                f'<div class="alert" style="margin-top:25px"><div class="alert-icon">!</div><div>'
                f'<strong>Possible delay point: {escape(risk_bottleneck)}</strong>'
                f'<p>{"OTC eligibility and a complete submission determine whether the rapid pathway applies." if category == "Over-the-counter" else "Comparable permits sometimes needed additional review or corrections. This is a historical pattern, not a guarantee."}</p>'
                f'</div></div></div>',
                unsafe_allow_html=True,
            )

        with interpretation_col:
            st.markdown(
                f'<div class="card"><div class="eyebrow">Quick interpretation</div><h3>What this means</h3>'
                f'<p class="muted">{("This project may move quickly if it remains eligible for the OTC pathway and the submission is complete." if category == "Over-the-counter" else "A complete submission can reduce avoidable delays. The main risk is additional review or corrections before the permit is issued.")}</p>'
                f'<div class="list-row"><div class="row-left"><div class="row-icon">01</div><div><div class="row-title">Review path</div><div class="row-sub">Comparable permit pathway</div></div></div></div>'
                f'<div class="list-row"><div class="row-left"><div class="row-icon">02</div><div><div class="row-title">Review departments</div><div class="row-sub">{"Trade requirements vary by scope" if category == "Over-the-counter" else "Historical evidence"}</div></div></div></div>'
                f'<div class="list-row"><div class="row-left"><div class="row-icon">03</div><div><div class="row-title">Inspections</div><div class="row-sub">After the permit is issued</div></div></div></div></div>',
                unsafe_allow_html=True,
            )
            quick_one, quick_two, quick_three = st.columns(3)
            with quick_one:
                if st.button(f"{steps} steps", key="quick_timeline", use_container_width=True):
                    st.session_state.page = "Timeline & risk"
                    st.rerun()
            with quick_two:
                review_button = "Review trade requirements" if category == "Over-the-counter" else f"{departments} departments"
                if st.button(review_button, key="quick_reviews", use_container_width=True):
                    st.session_state.page = "Review stages"
                    st.rerun()
            with quick_three:
                if st.button("View inspections", key="quick_inspections", use_container_width=True):
                    st.session_state.page = "Inspections"
                    st.rerun()
        st.markdown('<div class="section-head"><h2>Connected data sources</h2></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="source-strip"><div class="source"><b>01</b> Permit applications</div>'
            '<div class="source"><b>02</b> Permit addenda / routing</div>'
            '<div class="source"><b>03</b> Planning and DBI guidance</div>'
            '<div class="source"><b>04</b> Building inspections</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="card" style="margin-top:22px"><div class="eyebrow">Your PermitPulse plan</div>'
            '<h2>Continue through the project, not just the prediction</h2>'
            '<p class="muted">Use <b>Preparation & filing</b> for possible permits, documents, role-specific guidance, and official links. Use <b>Inspections</b> after issuance, and use <b>Financial impact</b> to understand the schedule exposure.</p></div>',
            unsafe_allow_html=True,
        )
        summary_text = build_project_summary(
            result,
            st.session_state.user_type,
            st.session_state.address,
            st.session_state.estimated_cost,
            st.session_state.scope,
        )
        st.download_button(
            "Download project readiness summary",
            data=summary_text,
            file_name="permitpulse_project_readiness_summary.txt",
            mime="text/plain",
            use_container_width=True,
        )


elif page == "New project":
    st.header("New project")
    st.caption("The model uses your description plus the project details you know. Unknown fields remain optional.")

    with st.form("project_form"):
        a, b = st.columns(2)
        with a:
            user_type = st.selectbox("Who are you?", ["Homeowner / property owner", "Contractor", "Architect / design professional", "Business owner", "Developer / owner representative"])
        with b:
            address = st.text_input("Project address or ZIP code", placeholder="Example: 94110 or a full project address")

        description = st.text_area("Describe the project in your own words", placeholder="Example: Convert my garage into an ADU and relocate the kitchen and plumbing.", height=130)

        with st.expander("Project details for a more precise estimate"):
            c1, c2, c3 = st.columns(3)
            with c1:
                estimated_cost = st.number_input("Estimated project value ($)", min_value=0.0, value=0.0, step=5000.0)
            with c2:
                plansets = st.number_input("Number of plan sets", min_value=0, max_value=50, value=0, step=1)
            with c3:
                proposed_units = st.number_input("Proposed units", min_value=0, max_value=500, value=0, step=1)
            c1, c2, c3 = st.columns(3)
            with c1:
                existing_stories = st.number_input("Existing stories", min_value=0, max_value=20, value=0, step=1)
            with c2:
                proposed_stories = st.number_input("Proposed stories", min_value=0, max_value=20, value=0, step=1)
            with c3:
                existing_units = st.number_input("Existing units", min_value=0, max_value=500, value=0, step=1)

        st.markdown("#### Project features")
        scope = {}
        c1, c2, c3 = st.columns(3)
        with c1:
            scope["structural"] = st.checkbox("Structural work")
            scope["foundation"] = st.checkbox("Foundation work")
            scope["addition"] = st.checkbox("Addition or expansion")
            scope["ADU"] = st.checkbox("ADU")
        with c2:
            scope["change_of_use"] = st.checkbox("Change of use")
            scope["demolition"] = st.checkbox("Demolition")
            scope["fire"] = st.checkbox("Fire-related work")
            scope["electrical"] = st.checkbox("Electrical work")
        with c3:
            scope["plumbing"] = st.checkbox("Plumbing work")
            scope["mechanical"] = st.checkbox("Mechanical/HVAC work")
            scope["roofing"] = st.checkbox("Roofing work")
            scope["sign"] = st.checkbox("Sign or exterior sign work")
        c1, c2 = st.columns(2)
        with c1:
            scope["stories"] = st.checkbox("Changes building stories or height")
        with c2:
            scope["units"] = st.checkbox("Changes dwelling or business units")

        submitted = st.form_submit_button("Analyze project", type="primary", use_container_width=True)

    if submitted:
        if not description.strip():
            st.warning("Please enter a project description first.")
        else:
            inputs = {
                "description": description,
                "zipcode": address,
                "estimated_cost": estimated_cost,
                "plansets": plansets,
                "existing_stories": existing_stories,
                "proposed_stories": proposed_stories,
                "existing_units": existing_units,
                "proposed_units": proposed_units,
                "adu": "Yes" if scope["ADU"] else "No",
            }
            inputs.update(scope_flags(scope))
            try:
                st.session_state.analysis_result = predict_project(description, inputs)
                st.session_state.project_inputs = inputs
                st.session_state.scope = scope
                st.session_state.user_type = user_type
                st.session_state.address = address
                st.session_state.description = description
                st.session_state.estimated_cost = estimated_cost
                st.session_state.page = "Overview"
                st.rerun()
            except Exception as error:
                st.error("The selected model bundles could not score this project.")
                st.exception(error)


elif page == "Timeline & risk":
    result = st.session_state.analysis_result
    scope = st.session_state.scope
    if result is None:
        st.warning("Analyze a project first.")
    else:
        category = str(result.get("category") or "Unknown")
        estimate = estimate_labels(result)
        band_label = "OTC timing category" if result.get("bucket") else "P50–P90 planning band"
        st.markdown('<div class="page-title">Estimated permit timeline</div><div class="page-subtitle">The estimate uses historical permit characteristics similar to the project you described.</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:18px">'
            f'<div class="metric-card teal"><div class="metric-label">{escape(estimate["typical_label"])}</div><div class="metric-value">{escape(estimate["typical_value"])}</div><div class="metric-sub">{escape(estimate["typical_sub"])}</div></div>'
            f'<div class="metric-card blue"><div class="metric-label">{band_label}</div><div class="metric-value" style="font-size:1.45rem">{escape(estimate["band"])}</div><div class="metric-sub">Use for schedule planning</div></div>'
            f'<div class="metric-card orange"><div class="metric-label">{escape(estimate["p90_label"])}</div><div class="metric-value">{escape(estimate["p90_value"])}</div><div class="metric-sub">{escape(estimate["p90_sub"])}</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="card" style="margin-top:18px;background:#edf8f7;border-color:#c6ece6">'
            f'<div class="eyebrow" style="color:#137c70">How to read this estimate</div>'
            f'<p class="muted">{escape(estimate["explanation"])}</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="section-head"><h2>Historical risk signals</h2></div>', unsafe_allow_html=True)
        signals = risk_signals(category, scope, result.get("higher_delay_days"))
        risk_cards = "".join(
            f'<div class="card risk-card"><div class="metric-label">Signal {idx:02d}</div><h3>{escape(signal)}</h3><p class="muted">Based on the current project scope and comparable historical patterns.</p></div>'
            for idx, signal in enumerate(signals[:3], start=1)
        )
        st.markdown(f'<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:18px">{risk_cards}</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-head"><h2>What to do next</h2></div>', unsafe_allow_html=True)
        next_steps = [
            ("1", "Confirm the permit category", "Review the AI interpretation before relying on the estimate."),
            ("2", "Review likely bottlenecks", "See which stages and departments may require attention."),
            ("3", "Prepare the submission", "Use the project checklist and official links before filing."),
        ]
        rows = "".join(
            f'<div class="list-row"><div class="row-left"><div class="row-icon">{num}</div><div><div class="row-title">{title}</div><div class="row-sub">{sub}</div></div></div><span class="badge blue">Review</span></div>'
            for num, title, sub in next_steps
        )
        process = pd.DataFrame(process_steps(category), columns=["Step", "Stage", "What it means"])
        st.markdown(f'<div class="two-col"><div class="card">{rows}</div><div class="card"><h3>Likely process pathway</h3><p class="muted">{escape("OTC permits use a rapid station-based pathway." if category == "Over-the-counter" else "Formal-review permits may go through planning, code review, corrections, and recheck before issuance.")}</p></div></div>', unsafe_allow_html=True)
        with st.expander("Show pathway details"):
            st.dataframe(process, hide_index=True, use_container_width=True)
        st.markdown('<div class="section-head"><h2>Preparation checklist</h2></div>', unsafe_allow_html=True)
        checklist_items = checklist(category, scope)[:8]
        role_items = role_guidance(st.session_state.user_type, category, scope)[:4]
        checklist_html = "".join(f'<div class="list-row"><div class="row-left"><div class="row-icon">✓</div><div class="row-title">{escape(item)}</div></div></div>' for item in checklist_items)
        role_html = "".join(f'<div class="list-row"><div class="row-left"><div class="row-icon">→</div><div class="row-title">{escape(item)}</div></div></div>' for item in role_items)
        st.markdown(f'<div class="two-col"><div class="card"><div class="eyebrow">Before submission</div>{checklist_html}</div><div class="card"><div class="eyebrow">For {escape(st.session_state.user_type)}</div>{role_html}</div></div>', unsafe_allow_html=True)


elif page in {"Review path", "Review stages"}:
    result = st.session_state.analysis_result
    if result is None:
        st.warning("Analyze a project first.")
    else:
        category = result["category"]
        st.markdown('<div class="page-title">Where might the permit get stuck?</div><div class="page-subtitle">These are historical patterns from routing records for comparable San Francisco permits.</div>', unsafe_allow_html=True)
        if category == "Over-the-counter":
            st.markdown('<div class="good"><b>OTC pathway</b><br>OTC permits follow a rapid permitting pathway and are analyzed separately from the formal First Review and Recheck table.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="signal"><b>Formal review</b><br>Projects in this route may involve multiple departments and a correction loop before issuance.</div>', unsafe_allow_html=True)
        planning_title, planning_reasons = planning_screen(category, st.session_state.scope)
        planning_items = "".join(f'<li>{escape(reason)}</li>' for reason in planning_reasons)
        st.markdown(
            f'<div class="card" style="margin-top:18px"><div class="eyebrow">Preliminary planning screen</div>'
            f'<h3>{escape(planning_title)}</h3><ul>{planning_items}</ul>'
            f'<p class="muted">This is an informational screen based on the intake. Confirm the actual requirement with San Francisco Planning and DBI.</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="section-head"><h2>Historical review workflow</h2></div>', unsafe_allow_html=True)
        workflow = [
            ("✓", "Application", "Filed", "done"),
            ("✓", "Intake", "Initial review", "done"),
            ("!", "Plan review" if category != "Over-the-counter" else "Rapid review", "Highest risk" if category != "Over-the-counter" else "Eligibility", "warn"),
            ("4", "Corrections", "Possible hold", ""),
            ("5", "Issuance", "Permit issued", ""),
        ]
        stage_html = "".join(f'<div class="stage {state}"><div class="dot">{dot}</div><strong>{title}</strong><small>{sub}</small></div>' for dot, title, sub, state in workflow)
        st.markdown(f'<div class="card"><div class="timeline">{stage_html}</div></div>', unsafe_allow_html=True)
        table, evidence_source, evidence_message = review_evidence_for_category(category)
        if category == "Over-the-counter":
            selected_trade_work = []
            for key, label in [
                ("electrical", "electrical"),
                ("plumbing", "plumbing"),
                ("mechanical", "mechanical / HVAC"),
                ("fire", "fire-related"),
            ]:
                if st.session_state.scope.get(key):
                    selected_trade_work.append(label)
            trade_text = (
                f"The intake selected {', '.join(selected_trade_work)} work, so separate trade review or inspection requirements may apply."
                if selected_trade_work
                else "No separate trade work was selected in the intake; verify the final scope before filing."
            )
            st.info(
                "OTC permits are not shown in the formal department benchmark because the rapid station-based pathway is analyzed separately. "
                "That does not mean no other department or trade requirement can apply."
            )
            st.markdown(
                f'<div class="card"><div class="eyebrow">What this means for your project</div>'
                f'<h3>Rapid pathway, with scope-specific checks</h3>'
                f'<p class="muted">{escape(trade_text)}</p>'
                f'<p class="muted">Confirm OTC eligibility, required trade permits, and inspection steps with DBI before construction.</p></div>',
                unsafe_allow_html=True,
            )
        elif table is not None and not table.empty:
            sample_note = ""
            if "review_rows" in table.columns:
                review_rows = pd.to_numeric(
                    table["review_rows"],
                    errors="coerce",
                ).fillna(0)
                reliable = table[review_rows >= 30].copy()
                if not reliable.empty:
                    table = reliable
                    sample_note = "Showing groups with at least 30 review records; smaller groups can produce unstable percentages."
                else:
                    sample_note = "All returned groups have fewer than 30 review records; interpret percentages cautiously."
            sort_col = "delay_rate_pct" if "delay_rate_pct" in table.columns else table.columns[0]
            table = table.sort_values(sort_col, ascending=False)
            st.markdown('<div class="section-head"><h2>Where comparable permits were reviewed</h2></div>', unsafe_allow_html=True)
            columns = [c for c in ["review_type", "department", "delay_rate_pct", "review_rows", "unique_permits", "median_days", "p90_days"] if c in table.columns]
            display_table = table[columns].head(10).copy()
            display_table = display_table.rename(
                columns={
                    "review_type": "Review stage",
                    "department": "Department",
                    "delay_rate_pct": "Historical delay rate (%)",
                    "review_rows": "Review records",
                    "unique_permits": "Permits represented",
                    "median_days": "Typical review days",
                    "p90_days": "Higher-delay review days",
                }
            )
            if "Department" in display_table.columns:
                display_table["Department"] = display_table["Department"].map(department_label)
            st.dataframe(
                display_table,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Historical delay rate (%)": st.column_config.NumberColumn(format="%.1f"),
                },
            )
            if sample_note:
                st.caption(sample_note)
            st.caption("Source: live San Francisco review records. Historical patterns do not guarantee which department will delay a future permit.")
        else:
            st.info("No reliable department benchmark was found for this category in the connected review data.")
            st.caption(f"BigQuery status: {evidence_message}")


elif page == "Preparation & filing":
    result = st.session_state.analysis_result
    if result is None:
        st.warning("Analyze a project first.")
    else:
        category = str(result.get("category") or "Unknown")
        scope = st.session_state.scope
        st.markdown('<div class="eyebrow">Before you submit</div><div class="page-title">Preparation & filing</div><div class="page-subtitle">Use the model result as a starting point, then verify the official requirements for your project.</div>', unsafe_allow_html=True)
        requirements = likely_requirements(category, scope)
        requirement_html = "".join(
            f'<div class="list-row"><div class="row-left"><div class="row-icon">{idx:02d}</div><div><div class="row-title">{escape(title)}</div><div class="row-sub">{escape(detail)}</div></div></div><span class="badge orange">Confirm</span></div>'
            for idx, (title, detail) in enumerate(requirements, start=1)
        )
        st.markdown(f'<div class="card"><div class="eyebrow">Likely permits and reviews</div><h2>{escape(category)}</h2><p class="muted">These are possible requirements based on the description and selected scope—not a final City determination.</p>{requirement_html}</div>', unsafe_allow_html=True)

        checklist_items = checklist(category, scope)
        role_items = role_guidance(st.session_state.user_type, category, scope)
        document_html = "".join(f'<div class="list-row"><div class="row-left"><div class="row-icon">✓</div><div class="row-title">{escape(item)}</div></div></div>' for item in checklist_items)
        role_html = "".join(f'<div class="list-row"><div class="row-left"><div class="row-icon">→</div><div class="row-title">{escape(item)}</div></div></div>' for item in role_items)
        st.markdown(f'<div class="two-col" style="margin-top:18px"><div class="card"><div class="eyebrow">Documents and preparation</div>{document_html}</div><div class="card"><div class="eyebrow">Guidance for {escape(st.session_state.user_type)}</div>{role_html}</div></div>', unsafe_allow_html=True)

        links_html = "".join(f'<div class="list-row"><div class="row-left"><div class="row-icon">↗</div><a href="{link}" target="_blank">{escape(name)}</a></div><span class="badge blue">Official</span></div>' for name, link in filing_links(category, scope))
        st.markdown(f'<div class="card" style="margin-top:18px"><div class="eyebrow">Where to file and verify</div>{links_html}<p class="muted" style="margin-top:14px">Official requirements, fees, forms, and routing criteria can change. Verify the current instructions before submitting.</p></div>', unsafe_allow_html=True)


elif page == "Inspections":
    result = st.session_state.analysis_result
    scope = st.session_state.scope

    if result is None:
        st.warning("Analyze a project first.")
    else:
        st.markdown('<div class="eyebrow">After issuance</div><div class="page-title">Plan the inspection steps</div><div class="page-subtitle">Use the work you selected to prepare for likely inspections after the permit is issued.</div>', unsafe_allow_html=True)

        inspection_history = inspection_history_summary()
        inspection_plan = likely_inspection_steps(result.get("category"), scope, inspection_history)
        trade_steps = [item[0] for item in inspection_plan if item[0] != "Final inspection"]
        scope_signal = ", ".join(trade_steps[:2]) if trade_steps else "Final inspection"
        history_status = "Historical matches available" if inspection_history else "Scope guidance only"

        st.markdown(
            f'<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:18px">'
            f'<div class="metric-card blue"><div class="metric-label">Likely inspection steps</div><div class="metric-value">{len(inspection_plan)}</div><div class="metric-sub">{escape(scope_signal)}</div></div>'
            f'<div class="metric-card teal"><div class="metric-label">Historical context</div><div class="metric-value" style="font-size:1.35rem">{escape(history_status)}</div><div class="metric-sub">Used as context, not a prediction</div></div>'
            f'<div class="metric-card orange"><div class="metric-label">Repeat visits</div><div class="metric-value" style="font-size:1.35rem">Not predicted</div><div class="metric-sub">Depends on inspection results</div></div></div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-head"><h2>What to prepare for</h2></div>', unsafe_allow_html=True)
        display_plan = pd.DataFrame(
            [
                (f"{index:02d}", label, reason, evidence)
                for index, (label, reason, evidence) in enumerate(inspection_plan, start=1)
            ],
            columns=["Step", "Likely inspection", "Why it may apply", "Evidence / next action"],
        )
        st.dataframe(display_plan, hide_index=True, use_container_width=True)

        if inspection_history:
            st.caption(
                f"Historical context comes from {inspection_history['rows']:,} inspection records. "
                "The matching counts support the checklist but do not predict the exact inspections for this permit."
            )

        checklist_rows = [
            "Keep the issued permit and approved plans available at the job site.",
            "Schedule the inspection before covering work that needs to be seen.",
            "Have the permit/application number ready when requesting an inspection.",
            "Do not assume an OTC permit removes trade or inspection requirements.",
        ]
        checklist_html = "".join(
            f'<div class="list-row"><div class="row-left"><div class="row-icon">✓</div><div class="row-title">{escape(item)}</div></div></div>'
            for item in checklist_rows
        )
        inspection_role = (
            "Contractors generally need the permit application number and contractor account information to schedule online."
            if st.session_state.user_type == "Contractor"
            else "Keep the permit application number available; DBI provides separate instructions for contractors and the general public."
        )
        st.markdown(
            f'<div class="two-col"><div class="card"><div class="eyebrow">Before requesting an inspection</div>{checklist_html}</div>'
            f'<div class="card"><div class="eyebrow">Scheduling</div><p class="muted">{escape(inspection_role)}</p>'
            f'<a href="https://www.sf.gov/schedule-and-pay-your-inspection" target="_blank">Open official DBI inspection instructions →</a>'
            f'<p class="muted" style="margin-top:14px">Inspection scheduling is separate from the filing-to-issuance estimate. Confirm the exact sequence with DBI after issuance.</p></div></div>',
            unsafe_allow_html=True,
        )


elif page == "Financial impact":
    result = st.session_state.analysis_result
    if result is None:
        st.warning("Analyze a project first.")
    else:
        st.markdown('<div class="eyebrow">Project planning</div><div class="page-title">Permit fees and project planning</div><div class="page-subtitle">Understand what may affect official fees, and optionally estimate your own exposure to a numeric permit delay.</div>', unsafe_allow_html=True)
        show_financial_impact(st.session_state.user_type, st.session_state.address, st.session_state.estimated_cost, result)


elif page == "Sources & method":
    st.markdown('<div class="page-title">Sources & methodology</div><div class="page-subtitle">What the app uses, how the estimate is produced, and what it cannot guarantee.</div>', unsafe_allow_html=True)
    st.markdown('<div class="card"><div class="eyebrow">How PermitPulse works</div><h2>Description → category → route-specific estimate → review pathway → preparation guidance</h2><p class="muted">The app combines historical San Francisco permit records with selected machine-learning models. It is a planning aid, not an official determination.</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-head"><h2>Data sources</h2></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="method-grid">'
        '<div class="method-card"><span class="badge blue">Source 01</span><h3>Permit applications</h3><p class="muted">Permit category, project features, dates, units, cost, use, and description fields used for classification and processing estimates.</p><div class="source-note">Analysis period: 2005–2024</div></div>'
        '<div class="method-card"><span class="badge green">Source 02</span><h3>Permit routing and review</h3><p class="muted">Review stages, departments, stations, SLA targets, and delay patterns used for bottleneck context.</p><div class="source-note">Formal review is separate from the OTC route</div></div>'
        '<div class="method-card"><span class="badge orange">Source 03</span><h3>Planning and DBI guidance</h3><p class="muted">Official department and permit-center resources linked from the app for filing preparation.</p><div class="source-note">Verify current requirements before filing</div></div>'
        '<div class="method-card"><span class="badge red">Source 04</span><h3>Building inspections</h3><p class="muted">Inspection descriptions and codes used for preliminary post-issuance planning signals.</p><div class="source-note">Inspection planning is separate from issuance time</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    bq_metadata = discover_bigquery_sources()
    bq_source = choose_bigquery_review_source(bq_metadata)
    if bq_metadata.get("connected") and bq_source:
        st.success(f"BigQuery connected: {BQ_PROJECT}.{BQ_DATASET}. Review evidence source: {bq_source}.")
    elif bq_metadata.get("connected"):
        st.warning("BigQuery connected, but no review table with permit_category and department was found. The app will use the local review extract.")
    else:
        st.warning(f"BigQuery is not connected in this environment. {bq_metadata.get('message', '')}")
    st.markdown('<div class="section-head"><h2>Model routing</h2></div>', unsafe_allow_html=True)
    st.markdown('<div class="card"><p class="muted">The app uses one selected route per project so the output is explainable.</p><ul><li><b>Linear SVM</b> classifies the project description.</li><li><b>OTC classifier</b> predicts Same day, 1–30 days, or 31+ days.</li><li><b>HistGradientBoosting</b> supplies the Alterations/repairs range.</li><li><b>LightGBM</b> supplies Demolition, New construction, and Signs ranges.</li><li><b>Historical benchmark</b> is used for the low-support Other category.</li></ul></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-head"><h2>Validation snapshot</h2></div>', unsafe_allow_html=True)
    validation_snapshot = pd.DataFrame([
        {"Route": "OTC bucket classifier", "Evaluation": "Test", "Primary result": "63.91% accuracy", "Interpretation": "Bucket output; not numeric P50/P90"},
        {"Route": "Alterations/repairs · HistGradientBoosting", "Evaluation": "Test range", "Primary result": "98.61% P90 coverage", "Interpretation": "P50 MAE 128.18 days"},
        {"Route": "Demolition · LightGBM", "Evaluation": "Test range", "Primary result": "100.00% P90 coverage", "Interpretation": "P50 MAE 164.50 days"},
        {"Route": "New construction · LightGBM", "Evaluation": "Test range", "Primary result": "97.33% P90 coverage", "Interpretation": "P50 MAE 207.77 days"},
        {"Route": "Signs · calibrated range", "Evaluation": "Test range", "Primary result": "97.60% P90 coverage", "Interpretation": "P50 MAE 29.90 days"},
        {"Route": "Other · historical fallback", "Evaluation": "Low support", "Primary result": "No production model", "Interpretation": "Show uncertainty explicitly"},
    ])
    st.dataframe(validation_snapshot, hide_index=True, use_container_width=True)
    st.caption("These metrics describe held-out evaluation results from the selected route experiments. They do not guarantee the outcome of an individual future permit.")
    st.markdown('<div class="section-head"><h2>Official resources</h2></div>', unsafe_allow_html=True)
    resources = {
        "San Francisco Department of Building Inspection": "https://www.sf.gov/departments--department-building-inspection",
        "San Francisco Planning Department": "https://www.sf.gov/departments--planning-department",
        "SF Permit Center": "https://www.sf.gov/departments--permit-center",
        "Permit application timelines and extensions": "https://www.sf.gov/permit-application-timelines-expiration-and-extensions",
        "Schedule and pay for an inspection": "https://www.sf.gov/schedule-and-pay-your-inspection",
        "Building permit addenda with routing data": "https://data.sf.gov/Housing-and-Buildings/Building-Permit-Addenda-with-Routing/87xy-gk8d",
    }
    for name, link in resources.items():
        st.markdown(f"- [{name}]({link})")
    st.caption("City requirements, forms, and fees can change. Verify current instructions before filing.")


st.markdown("---")
st.markdown('<p class="muted">PermitPulse combines historical San Francisco permit data, NLP classification, route-specific processing models, and preparation guidance.</p>', unsafe_allow_html=True)