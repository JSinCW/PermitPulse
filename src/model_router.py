from datetime import date
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd


MODEL_DIR = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "models"
)

CATEGORY_MODEL = joblib.load(
    MODEL_DIR / "permit_category_text_svm.joblib"
)

OTC_BUNDLE = joblib.load(
    MODEL_DIR / "otc_bucket_classifier_bundle.joblib"
)

HGB_BUNDLE = joblib.load(
    MODEL_DIR / "histgb_non_otc_range_bundle.joblib"
)

LGBM_BUNDLE = joblib.load(
    MODEL_DIR / "lgbm_non_otc_range_bundle.joblib"
)

SIGNS_CALIBRATION = joblib.load(
    MODEL_DIR / "signs_calibration_bundle.joblib"
)


def predict_category(description):
    description = str(description).strip()

    if not description:
        raise ValueError(
            "Project description cannot be empty."
        )

    prediction = CATEGORY_MODEL.predict(
        [description]
    )[0]

    return str(prediction)


def canonical_category(category):
    key = re.sub(
        r"[^a-z0-9]+",
        " ",
        str(category).lower()
    ).strip()

    if "over the counter" in key or key == "otc":
        return "Over-the-counter"

    if "alteration" in key or "repair" in key:
        return "Alterations/repairs"

    if "demolition" in key:
        return "Demolition"

    if "new construction" in key:
        return "New construction"

    if "sign" in key:
        return "Signs"

    return "Other"


def build_feature_row(
    bundle,
    project_inputs,
    category
):
    project_inputs = dict(project_inputs or {})

    feature_columns = list(
        bundle["feature_columns"]
    )

    categorical_features = set(
        bundle.get("categorical_features", [])
    )

    description = str(
        project_inputs.get("description", "")
    )

    today = date.today()

    project_inputs.setdefault(
        "filed_year",
        today.year
    )

    project_inputs.setdefault(
        "filed_month",
        today.month
    )

    project_inputs.setdefault(
        "filed_year_model",
        today.year
    )

    project_inputs.setdefault(
        "description_length",
        len(description)
    )

    project_inputs.setdefault(
        "description_word_count",
        len(description.split())
    )

    project_inputs.setdefault(
        "description_missing",
        int(not description.strip())
    )

    project_inputs.setdefault(
        "permit_category",
        category
    )

    # Match alternate column names used by different models.
    if (
        "application_submission_method"
        in feature_columns
        and "application_submission_method"
        not in project_inputs
    ):
        project_inputs[
            "application_submission_method"
        ] = project_inputs.get(
            "submission_method",
            "__MISSING__"
        )

    if (
        "neighborhoods_-_analysis_boundaries"
        in feature_columns
        and "neighborhoods_-_analysis_boundaries"
        not in project_inputs
    ):
        project_inputs[
            "neighborhoods_-_analysis_boundaries"
        ] = project_inputs.get(
            "neighborhood",
            "__MISSING__"
        )

    # Derive simple text indicators when absent.
    text = description.lower()

    text_flags = {
        "has_adu_description": "adu" in text,
        "has_structural_work": (
            "structural" in text
            or "foundation" in text
        ),
        "has_foundation_work": (
            "foundation" in text
        ),
        "has_addition_work": (
            "addition" in text
            or "expansion" in text
        ),
        "has_fire_work": "fire" in text,
        "has_change_of_use": (
            "change of use" in text
        ),
        "has_demolition_work": (
            "demolition" in text
        ),
        "has_electrical_work": (
            "electrical" in text
        ),
        "has_plumbing_work": (
            "plumbing" in text
        ),
        "has_mechanical_work": (
            "mechanical" in text
        ),
        "has_roofing_work": (
            "roof" in text
        ),
    }

    for column, value in text_flags.items():
        project_inputs.setdefault(
            column,
            int(value)
        )

    if "adu" not in project_inputs:
        project_inputs["adu"] = (
            "Yes"
            if project_inputs.get(
                "has_adu_description",
                0
            )
            else "__MISSING__"
        )

    missing_label = "__MISSING__"

    if bundle.get("model_name") == "LightGBM":
        missing_label = "Unknown"

    numeric_features = set(
        bundle.get("numeric_features", [])
    )

    row = {}

    for column in feature_columns:
        value = project_inputs.get(column)

        if value is None or value == "":
            if column in categorical_features:
                value = missing_label
            else:
                value = np.nan

        if column in numeric_features:
            if isinstance(value, str):
                normalized = value.strip().lower()

                if normalized in {"yes", "true", "y"}:
                    value = 1
                elif normalized in {"no", "false", "n"}:
                    value = 0

            value = pd.to_numeric(
                value,
                errors="coerce"
            )

        row[column] = value

    return pd.DataFrame([row])


def predict_otc(project_inputs):
    bundle = OTC_BUNDLE

    frame = build_feature_row(
        bundle,
        project_inputs,
        "Over-the-counter"
    )

    categorical_features = [
        column
        for column in bundle[
            "categorical_features"
        ]
        if column in frame.columns
    ]

    X = pd.get_dummies(
        frame,
        columns=categorical_features,
        dummy_na=True
    )

    X = X.reindex(
        columns=bundle["dummy_columns"],
        fill_value=0
    )

    training_medians = bundle[
        "training_medians"
    ]

    for column in X.columns:
        if X[column].isna().any():
            X[column] = X[column].fillna(
                training_medians.get(column, 0)
            )

    X.columns = bundle[
        "safe_feature_names"
    ]

    model = bundle["model"]

    bucket_id = int(
        model.predict(X)[0]
    )

    labels = bundle["bucket_labels"]

    result = {
        "category": "Over-the-counter",
        "route": "OTC bucket classifier",
        "bucket": labels[bucket_id],
    }

    if hasattr(model, "predict_proba"):
        result["confidence"] = round(
            float(
                model.predict_proba(X).max()
            ),
            3
        )

    return result


def predict_range(
    bundle,
    project_inputs,
    category,
    route_name
):
    frame = build_feature_row(
        bundle,
        project_inputs,
        category
    )

    p50 = float(
        bundle["p50_model"].predict(frame)[0]
    )

    p90 = float(
        bundle["p90_model"].predict(frame)[0]
    )

    p50 = max(0.0, p50)
    p90 = max(p50, p90)

    return {
        "category": category,
        "route": route_name,
        "estimated_days": round(p50, 1),
        "higher_delay_days": round(p90, 1),
    }


def predict_project(
    description,
    project_inputs=None,
    category_override=None
):
    project_inputs = dict(project_inputs or {})
    project_inputs["description"] = description

    predicted_category = predict_category(description)

    selected_category = (
        category_override
        if category_override
        else predicted_category
    )

    category = canonical_category(selected_category)

    # Ensure the selected category is used by the downstream model
    project_inputs["permit_category"] = category

    if category == "Over-the-counter":
        return predict_otc(project_inputs)

    if category == "Alterations/repairs":
        return predict_range(
            HGB_BUNDLE,
            project_inputs,
            category,
            "HistGradientBoosting range model"
        )

    if category in {
        "Demolition",
        "New construction"
    }:
        return predict_range(
            LGBM_BUNDLE,
            project_inputs,
            category,
            "LightGBM range model"
        )

    if category == "Signs":
        result = predict_range(
            LGBM_BUNDLE,
            project_inputs,
            category,
            "Calibrated Signs range model"
        )

        result["higher_delay_days"] = round(
            result["higher_delay_days"]
            + SIGNS_CALIBRATION["p90_adjustment_days"],
            1
        )

        return result

    p50 = LGBM_BUNDLE["category_p50"].get(
        "Other",
        LGBM_BUNDLE["fallback_p50"]
    )

    p90 = LGBM_BUNDLE["category_p90"].get(
        "Other",
        LGBM_BUNDLE["fallback_p90"]
    )

    return {
        "category": "Other",
        "route": "Historical benchmark",
        "estimated_days": round(float(p50), 1),
        "higher_delay_days": round(float(p90), 1),
        "low_support": True,
    }