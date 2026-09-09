"""
Rule-based AI features that sit on top of the trained model without retraining it:
business insights, what-if comparison, business recommendations, and forecast
explanation (SHAP if available, otherwise a clearly-labeled sensitivity scan).

Everything here is deterministic and works with zero external services. An LLM
integration is offered as a strictly optional enhancement (see generate_llm_insight)
and the app must never require it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Optional

from src.preprocessing import FEATURE_RANGES, ProductInputs
from src.prediction import predict_sales
from src.utils import pct_change, safe_divide

# Unit-demand terciles derived from Train.csv (Item_Outlet_Sales / Item_MRP quantiles).
DEMAND_TERCILES = (11.0, 19.0)


def _level_from_range(value: float, low: float, high: float) -> str:
    span = high - low
    if span <= 0:
        return "Moderate"
    position = (value - low) / span
    if position < 1 / 3:
        return "Low"
    if position < 2 / 3:
        return "Moderate"
    return "High"


def classify_demand_level(units: float) -> str:
    low, high = DEMAND_TERCILES
    if units < low:
        return "Low"
    if units < high:
        return "Moderate"
    return "High"


def classify_mrp(value: float) -> str:
    r = FEATURE_RANGES["Item_MRP"]
    return _level_from_range(value, r["min"], r["max"])


def classify_visibility(value: float) -> str:
    r = FEATURE_RANGES["Item_Visibility"]
    return _level_from_range(value, r["min"], r["max"])


def classify_weight(value: float) -> str:
    r = FEATURE_RANGES["Item_Weight"]
    return _level_from_range(value, r["min"], r["max"])


def generate_business_insight(inputs: ProductInputs, estimated_units: float) -> list[str]:
    """Deterministic, rule-based narrative. No LLM required."""
    demand_level = classify_demand_level(estimated_units)
    mrp_level = classify_mrp(inputs.item_mrp)
    vis_level = classify_visibility(inputs.item_visibility)

    insights = [f"Demand for this item is expected to be **{demand_level.lower()}**, at roughly {estimated_units:,.0f} estimated units."]

    if mrp_level == "High":
        insights.append("Its price sits in the upper range for this catalog, which is a meaningful contributor to the forecasted sales value.")
    elif mrp_level == "Low":
        insights.append("Its price sits in the lower range for this catalog, which caps the forecasted sales value even if unit volume is strong.")

    if vis_level == "Low":
        insights.append("Shelf visibility is low relative to typical products — improving placement could lift demand without a price change.")
    elif vis_level == "High":
        insights.append("Shelf visibility is strong, which is likely supporting the demand forecast.")

    if demand_level == "High" and mrp_level != "Low":
        insights.append("This combination of high demand and solid pricing suggests a strong revenue contributor worth prioritizing in inventory planning.")
    elif demand_level == "Low" and vis_level == "Low":
        insights.append("Low demand paired with low visibility suggests placement, not price, is the more likely lever to test first.")

    return insights


def generate_recommendations(inventory_status: str, demand_level: str, mrp_level: str) -> list[str]:
    """Transparent, rule-based recommendations — each one traceable to a specific input."""
    recs: list[str] = []

    if inventory_status == "Critical Stockout Risk":
        recs.append("Increase inventory immediately — current stock will not cover forecasted demand through the supplier lead time.")
    elif inventory_status == "Low Stock / Reorder Required":
        recs.append("Increase inventory — place a reorder to rebuild the safety buffer.")
    elif inventory_status == "Excess Inventory / Overstock":
        recs.append("Consider a promotion to accelerate sell-through and reduce holding costs on excess stock.")
        recs.append("Review pricing — a modest markdown may convert excess inventory into revenue faster than holding it.")
    else:
        recs.append("Maintain current inventory — stock levels are aligned with forecasted demand.")

    if demand_level == "Low":
        recs.append("Monitor demand closely; if it stays low, reduce future order quantities to avoid building excess stock.")
    if demand_level == "High" and mrp_level == "Low":
        recs.append("Review pricing — demand is high while price is comparatively low, suggesting room to test a price increase.")

    return recs


@dataclass
class WhatIfResult:
    original_units: float
    modified_units: float
    original_revenue: float
    modified_revenue: float
    units_diff: float
    revenue_diff: float
    units_pct_change: float
    revenue_pct_change: float


def run_what_if(original: ProductInputs, modified: ProductInputs) -> WhatIfResult:
    original_revenue = predict_sales(original)
    modified_revenue = predict_sales(modified)
    original_units = safe_divide(original_revenue, original.item_mrp)
    modified_units = safe_divide(modified_revenue, modified.item_mrp)

    return WhatIfResult(
        original_units=original_units,
        modified_units=modified_units,
        original_revenue=original_revenue,
        modified_revenue=modified_revenue,
        units_diff=modified_units - original_units,
        revenue_diff=modified_revenue - original_revenue,
        units_pct_change=pct_change(original_units, modified_units),
        revenue_pct_change=pct_change(original_revenue, modified_revenue),
    )


@dataclass
class SensitivityPoint:
    feature: str
    delta_pct: float
    input_value: float
    predicted_revenue: float


NUMERIC_FEATURES = ("item_mrp", "item_visibility", "item_weight")
SENSITIVITY_DELTAS = (-0.20, -0.10, 0.0, 0.10, 0.20)


def run_sensitivity_scan(base_inputs: ProductInputs) -> list[SensitivityPoint]:
    """
    Scenario-based input sensitivity: perturb one numeric feature at a time and
    observe how the model's prediction moves, holding all other inputs fixed.

    This is NOT model feature importance — it does not reveal how the model
    weighs features across the training population, only how *this specific
    prediction* reacts to local changes in each input. Labeled as such in the UI.
    """
    points: list[SensitivityPoint] = []
    for feature in NUMERIC_FEATURES:
        base_value = getattr(base_inputs, feature)
        for delta in SENSITIVITY_DELTAS:
            new_value = max(base_value * (1 + delta), 0.0)
            scenario = replace(base_inputs, **{feature: new_value})
            revenue = predict_sales(scenario)
            points.append(SensitivityPoint(feature=feature, delta_pct=delta * 100, input_value=new_value, predicted_revenue=revenue))
    return points


def try_shap_explanation(base_inputs: ProductInputs) -> Optional[dict]:
    """
    Attempt a real SHAP explanation using the actual trained LightGBM model.
    Returns None (never raises) if shap is not installed or fails for any reason —
    the caller must fall back to run_sensitivity_scan and label it clearly as
    scenario-based analysis, not model explainability.
    """
    try:
        import shap  # optional dependency, not in core requirements.txt

        from src.prediction import load_model
        from src.preprocessing import build_feature_row

        model = load_model()
        if model is None:
            return None

        feature_row = build_feature_row(base_inputs)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(feature_row)
        values = shap_values[0] if hasattr(shap_values, "__len__") else shap_values
        return dict(zip(feature_row.columns, [float(v) for v in values]))
    except Exception:
        return None


def generate_llm_insight(prompt: str) -> Optional[str]:
    """
    Strictly optional richer insight via an LLM, only used if ANTHROPIC_API_KEY is
    set in the environment. The app is fully functional without this — this
    function returns None (never raises) if no key is configured or the call fails.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic  # optional dependency, not in core requirements.txt

        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model="claude-sonnet-5",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text
    except Exception:
        return None
