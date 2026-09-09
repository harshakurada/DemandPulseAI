"""Page renderers. app.py just calls one of these based on the sidebar selection."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import streamlit as st

from src import model_info
from src.analytics import (
    classify_demand_level,
    classify_mrp,
    generate_business_insight,
    generate_llm_insight,
    generate_recommendations,
    run_sensitivity_scan,
    run_what_if,
    try_shap_explanation,
)
from src.inventory_engine import InventoryConfig, classify_inventory
from src.prediction import model_is_ready, predict_sales
from src.preprocessing import (
    CATEGORY_OPTIONS,
    FEATURE_RANGES,
    FAT_CONTENT_HELP,
    ProductInputs,
    default_inputs_for_outlet,
)
from src.utils import format_currency, format_number, format_percent, safe_divide
from components import charts, ui

DATA_PATH = "data/Train.csv"


def _has_forecast() -> bool:
    return st.session_state.get("last_inputs") is not None


def _prompt_run_forecast() -> None:
    st.info("Run a forecast on the **Demand Forecast** page first — this page builds on that prediction.")


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------

def render_overview_page() -> None:
    ready = model_is_ready()
    ui.page_header(
        "Dashboard",
        "Overview",
        "Retail Demand Forecasting & Inventory Intelligence System",
        badge=("Model Ready", ui.SUCCESS) if ready else ("Model Unavailable", ui.DANGER),
    )

    ui.kpi_row([
        {"label": "Problem Type", "value": model_info.PROBLEM_TYPE, "accent": ui.ACCENT},
        {"label": "Deployed Model", "value": "LightGBM", "accent": ui.ACCENT},
        {"label": "Input Features", "value": str(len(model_info.INPUT_FEATURES)), "accent": ui.ACCENT},
        {"label": "Training Rows", "value": f"{model_info.TRAINING_ROWS:,}", "accent": ui.ACCENT},
    ])

    st.write("")
    ui.section_title("What this platform does")
    ui.insight_list([
        "**Demand Forecast** — predicts sales value for a product/outlet combination using the trained LightGBM model.",
        "**Inventory Intelligence** — turns that forecast into a reorder point, safety stock and inventory health status against your actual stock on hand.",
        "**AI Insights** — deterministic, rule-based business narrative, what-if scenario comparison, and forecast explanation.",
        "**Analytics** — visual breakdown of inputs, scenarios, and the underlying training dataset.",
    ])

    if _has_forecast():
        st.write("")
        ui.section_title("Last Forecast Snapshot")
        ui.kpi_row([
            {"label": "Predicted Units", "value": format_number(st.session_state.last_units), "accent": ui.ACCENT},
            {"label": "Estimated Revenue", "value": format_currency(st.session_state.last_revenue), "accent": ui.SUCCESS},
            {"label": "Item MRP", "value": format_currency(st.session_state.last_inputs.item_mrp), "accent": ui.NEUTRAL},
        ])


# ---------------------------------------------------------------------------
# Demand Forecast
# ---------------------------------------------------------------------------

def _render_feature_form_defaults() -> ProductInputs:
    last = st.session_state.get("last_inputs")
    if last is not None:
        return last
    default_outlet = "OUT049"
    meta = default_inputs_for_outlet(default_outlet)
    return ProductInputs(
        item_weight=FEATURE_RANGES["Item_Weight"]["default"],
        item_fat_content="Low Fat",
        item_visibility=FEATURE_RANGES["Item_Visibility"]["default"],
        item_type="Dairy",
        item_mrp=FEATURE_RANGES["Item_MRP"]["default"],
        outlet_identifier=default_outlet,
        outlet_establishment_year=meta["Outlet_Establishment_Year"],
        outlet_size=meta["Outlet_Size"],
        outlet_location_type=meta["Outlet_Location_Type"],
        outlet_type=meta["Outlet_Type"],
    )


def render_forecast_page() -> None:
    ui.page_header("Prediction Engine", "Demand Forecast", "Predictions are produced by the actual trained model — models/best_model.pkl")

    if not model_is_ready():
        st.error("Model file not found. Place best_model.pkl in the models/ directory.")
        return

    defaults = _render_feature_form_defaults()

    with st.form("forecast_form"):
        st.markdown("**Core product features**")
        c1, c2, c3 = st.columns(3)
        item_mrp = c1.slider("Item MRP", FEATURE_RANGES["Item_MRP"]["min"], FEATURE_RANGES["Item_MRP"]["max"], float(defaults.item_mrp), help="Maximum retail price")
        item_visibility = c2.slider("Item Visibility", FEATURE_RANGES["Item_Visibility"]["min"], FEATURE_RANGES["Item_Visibility"]["max"], float(defaults.item_visibility), help="Share of display area allocated to this item")
        item_weight = c3.slider("Item Weight", FEATURE_RANGES["Item_Weight"]["min"], FEATURE_RANGES["Item_Weight"]["max"], float(defaults.item_weight), help="Product weight")

        with st.expander("Additional model features (required by the trained model)", expanded=False):
            st.caption(FAT_CONTENT_HELP)
            fc1, fc2 = st.columns(2)
            item_fat_content = fc1.selectbox("Item Fat Content", CATEGORY_OPTIONS["Item_Fat_Content"], index=CATEGORY_OPTIONS["Item_Fat_Content"].index(defaults.item_fat_content))
            item_type = fc2.selectbox("Item Type", CATEGORY_OPTIONS["Item_Type"], index=CATEGORY_OPTIONS["Item_Type"].index(defaults.item_type))

            st.caption("Selecting a real outlet auto-fills its known attributes; you may still override them for scenario testing.")
            outlet_identifier = st.selectbox("Outlet Identifier", CATEGORY_OPTIONS["Outlet_Identifier"], index=CATEGORY_OPTIONS["Outlet_Identifier"].index(defaults.outlet_identifier))
            outlet_meta = default_inputs_for_outlet(outlet_identifier)

            oc1, oc2, oc3 = st.columns(3)
            outlet_size = oc1.selectbox("Outlet Size", CATEGORY_OPTIONS["Outlet_Size"], index=CATEGORY_OPTIONS["Outlet_Size"].index(outlet_meta["Outlet_Size"]))
            outlet_location_type = oc2.selectbox("Outlet Location Type", CATEGORY_OPTIONS["Outlet_Location_Type"], index=CATEGORY_OPTIONS["Outlet_Location_Type"].index(outlet_meta["Outlet_Location_Type"]))
            outlet_type = oc3.selectbox("Outlet Type", CATEGORY_OPTIONS["Outlet_Type"], index=CATEGORY_OPTIONS["Outlet_Type"].index(outlet_meta["Outlet_Type"]))
            outlet_establishment_year = st.number_input("Outlet Establishment Year", min_value=1980, max_value=2026, value=int(outlet_meta["Outlet_Establishment_Year"]))

        submitted = st.form_submit_button("Predict & Analyze", type="primary", width='stretch')

    if submitted:
        inputs = ProductInputs(
            item_weight=item_weight,
            item_fat_content=item_fat_content,
            item_visibility=item_visibility,
            item_type=item_type,
            item_mrp=item_mrp,
            outlet_identifier=outlet_identifier,
            outlet_establishment_year=int(outlet_establishment_year),
            outlet_size=outlet_size,
            outlet_location_type=outlet_location_type,
            outlet_type=outlet_type,
        )
        with st.spinner("Running inference on the trained model..."):
            revenue = predict_sales(inputs)
        units = safe_divide(revenue, inputs.item_mrp)
        st.session_state.last_inputs = inputs
        st.session_state.last_revenue = revenue
        st.session_state.last_units = units
        st.toast(f"Forecast updated — {format_number(units)} units predicted.")

    if not _has_forecast():
        return

    inputs = st.session_state.last_inputs
    revenue = st.session_state.last_revenue
    units = st.session_state.last_units
    mae = model_info.DEPLOYED_MODEL_METRICS["mae"]
    relative_error = safe_divide(mae * 100, revenue, default=100.0)
    if relative_error < 20:
        confidence, conf_color = "High", ui.SUCCESS
    elif relative_error < 40:
        confidence, conf_color = "Moderate", ui.WARNING
    else:
        confidence, conf_color = "Low", ui.SUCCESS_SOFT

    demand_level = classify_demand_level(units)

    st.write("")
    ui.section_title("Results")
    ui.kpi_row([
        {"label": "Predicted Demand", "value": f"{format_number(units)} units", "accent": ui.ACCENT,
         "badge": (demand_level, ui.LEVEL_COLORS[demand_level])},
        {"label": "Estimated Revenue", "value": format_currency(revenue), "accent": ui.SUCCESS},
        {"label": "Forecast Range", "value": f"{format_currency(max(revenue - mae, 0))} – {format_currency(revenue + mae)}",
         "sublabel": "± test-set MAE", "accent": ui.NEUTRAL},
        {"label": "Forecast Confidence", "value": confidence, "accent": conf_color},
    ])
    st.caption(f"Range and confidence are derived from the deployed model's historical test-set MAE (₹{mae:.2f}), not a per-prediction statistical interval.")

    st.write("")
    ui.section_title("Key Input Summary")
    summary = pd.DataFrame([
        {"Feature": "Item MRP", "Value": format_number(inputs.item_mrp, 2)},
        {"Feature": "Item Visibility", "Value": format_number(inputs.item_visibility, 4)},
        {"Feature": "Item Weight", "Value": format_number(inputs.item_weight, 2)},
        {"Feature": "Item Fat Content", "Value": str(inputs.item_fat_content)},
        {"Feature": "Item Type", "Value": str(inputs.item_type)},
        {"Feature": "Outlet Identifier", "Value": str(inputs.outlet_identifier)},
        {"Feature": "Outlet Size", "Value": str(inputs.outlet_size)},
        {"Feature": "Outlet Location Type", "Value": str(inputs.outlet_location_type)},
        {"Feature": "Outlet Type", "Value": str(inputs.outlet_type)},
        {"Feature": "Outlet Establishment Year", "Value": str(inputs.outlet_establishment_year)},
    ])
    st.dataframe(summary, hide_index=True, width='stretch')


# ---------------------------------------------------------------------------
# Inventory Intelligence
# ---------------------------------------------------------------------------

def render_inventory_page(config: InventoryConfig) -> None:
    ui.page_header("Supply Chain", "Inventory Intelligence", "Demand forecast and current stock are independent inputs — stock is never simulated.")

    if not _has_forecast():
        _prompt_run_forecast()
        return

    units = st.session_state.last_units

    if "current_stock" not in st.session_state:
        st.session_state.current_stock = 0.0

    current_stock = st.number_input(
        "Current Stock on Hand (units)",
        min_value=0.0,
        step=1.0,
        key="current_stock",
        help="Enter your actual on-hand inventory. This is independent of the demand forecast.",
    )

    result = classify_inventory(demand_period_units=units, current_stock=current_stock, config=config)

    st.write("")
    ui.kpi_row([
        {"label": "Current Stock", "value": format_number(current_stock), "accent": ui.ACCENT},
        {"label": "Lead-Time Demand", "value": format_number(result.lead_time_demand), "accent": ui.NEUTRAL},
        {"label": "Safety Stock", "value": format_number(result.safety_stock), "accent": ui.NEUTRAL},
        {"label": "Reorder Point", "value": format_number(result.reorder_point), "accent": ui.WARNING},
    ])
    st.write("")
    ui.kpi_row([
        {"label": "Days of Inventory", "value": "∞" if result.days_of_inventory == float("inf") else format_number(result.days_of_inventory, 1), "accent": ui.ACCENT},
        {"label": "Inventory Gap", "value": format_number(result.inventory_gap), "sublabel": "Stock − Reorder Point", "accent": ui.ACCENT},
    ])

    st.write("")
    ui.status_banner(
        result.status,
        result.action,
        result.color,
        meta=f"Lead time {config.lead_time_days}d · Service level z={config.service_level_z:.2f}",
    )

    st.write("")
    ui.chart_card(charts.inventory_levels_chart(current_stock, result.safety_stock, result.lead_time_demand, result.reorder_point))

    st.session_state.last_inventory_status = result.status
    st.session_state.last_inventory_config = config


# ---------------------------------------------------------------------------
# AI Insights
# ---------------------------------------------------------------------------

def render_ai_insights_page() -> None:
    ui.page_header("Intelligence", "AI Insights", "Rule-based by default. No API key is required for the core application.")

    if not _has_forecast():
        _prompt_run_forecast()
        return

    inputs = st.session_state.last_inputs
    units = st.session_state.last_units

    tab1, tab2, tab3, tab4 = st.tabs(["Business Insights", "What-If Analysis", "Recommendations", "Forecast Explanation"])

    with tab1:
        st.write("")
        demand_level = classify_demand_level(units)
        mrp_level = classify_mrp(inputs.item_mrp)
        st.markdown(
            f"{ui.info_pill('Demand: ' + demand_level, ui.LEVEL_COLORS[demand_level])} "
            f"{ui.info_pill('Price: ' + mrp_level, ui.LEVEL_COLORS[mrp_level])}",
            unsafe_allow_html=True,
        )
        st.write("")
        insights = generate_business_insight(inputs, units)
        ui.insight_list(insights)

        st.write("")
        with st.expander("Optional: Generate richer AI insight via LLM (requires ANTHROPIC_API_KEY)"):
            if st.button("Generate Enhanced Insight"):
                prompt = (
                    f"Item MRP {inputs.item_mrp:.2f}, Visibility {inputs.item_visibility:.3f}, "
                    f"Weight {inputs.item_weight:.2f}, predicted units {units:.0f}. "
                    "Write a 2-sentence retail business insight."
                )
                enhanced = generate_llm_insight(prompt)
                if enhanced:
                    st.success(enhanced)
                else:
                    st.info("No ANTHROPIC_API_KEY configured (or the call failed) — showing rule-based insights above only. This is expected and the app works fully without it.")

    with tab2:
        st.write("")
        cap_col, badge_col = st.columns([5, 1])
        cap_col.caption("Drag any slider — the comparison below updates instantly, no button needed.")
        badge_col.markdown(ui.info_pill("● LIVE", ui.SUCCESS), unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        new_mrp = c1.slider("New Item MRP", FEATURE_RANGES["Item_MRP"]["min"], FEATURE_RANGES["Item_MRP"]["max"], float(inputs.item_mrp), key="wi_mrp")
        new_vis = c2.slider("New Item Visibility", FEATURE_RANGES["Item_Visibility"]["min"], FEATURE_RANGES["Item_Visibility"]["max"], float(inputs.item_visibility), key="wi_vis")
        new_weight = c3.slider("New Item Weight", FEATURE_RANGES["Item_Weight"]["min"], FEATURE_RANGES["Item_Weight"]["max"], float(inputs.item_weight), key="wi_weight")

        modified = replace(inputs, item_mrp=new_mrp, item_visibility=new_vis, item_weight=new_weight)
        result = run_what_if(inputs, modified)
        st.session_state.whatif_result = result

        st.write("")
        ui.kpi_row([
            {"label": "Units Difference", "value": format_number(result.units_diff),
             "sublabel": format_percent(result.units_pct_change),
             "accent": ui.SUCCESS if result.units_diff >= 0 else ui.DANGER},
            {"label": "Revenue Difference", "value": format_currency(result.revenue_diff),
             "sublabel": format_percent(result.revenue_pct_change),
             "accent": ui.SUCCESS if result.revenue_diff >= 0 else ui.DANGER},
            {"label": "New Scenario Revenue", "value": format_currency(result.modified_revenue), "accent": ui.ACCENT},
        ])
        st.write("")
        ui.chart_card(charts.scenario_comparison_chart(result.original_units, result.modified_units, result.original_revenue, result.modified_revenue))

    with tab3:
        st.write("")
        demand_level = classify_demand_level(units)
        mrp_level = classify_mrp(inputs.item_mrp)
        inventory_status = st.session_state.get("last_inventory_status", "Healthy Inventory")
        if "last_inventory_status" not in st.session_state:
            st.caption("No inventory computed yet — recommendations below assume a healthy baseline. Visit Inventory Intelligence for stock-specific guidance.")
        recs = generate_recommendations(inventory_status, demand_level, mrp_level)
        ui.insight_list(recs, accent=ui.WARNING)

    with tab4:
        st.write("")
        st.caption("Model explainability (SHAP) is used when available; otherwise a clearly labeled scenario-based sensitivity scan is shown instead.")
        shap_values = try_shap_explanation(inputs)
        if shap_values:
            st.success("Showing real SHAP feature attributions for this prediction (model explainability).")
            shap_df = pd.DataFrame(sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True), columns=["Feature", "SHAP Value"])
            st.dataframe(shap_df, hide_index=True, width='stretch')
        else:
            st.warning("SHAP is not installed/available — showing a scenario-based input sensitivity analysis instead. This shows how THIS prediction reacts to input changes, not the model's global feature importance.")
            points = run_sensitivity_scan(inputs)
            points_df = pd.DataFrame([p.__dict__ for p in points])
            ui.chart_card(charts.sensitivity_chart(points_df))


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _load_training_data() -> pd.DataFrame | None:
    try:
        return pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        return None


def render_analytics_page() -> None:
    ui.page_header("Reporting", "Analytics", "Every chart here ties back to a real prediction, scenario, or the training dataset.")

    if not _has_forecast():
        _prompt_run_forecast()
        return

    inputs = st.session_state.last_inputs
    units = st.session_state.last_units
    revenue = st.session_state.last_revenue

    mrp_pct = min(max(safe_divide((inputs.item_mrp - FEATURE_RANGES["Item_MRP"]["min"]) * 100, FEATURE_RANGES["Item_MRP"]["max"] - FEATURE_RANGES["Item_MRP"]["min"]), 0), 100)
    vis_pct = min(max(safe_divide((inputs.item_visibility - FEATURE_RANGES["Item_Visibility"]["min"]) * 100, FEATURE_RANGES["Item_Visibility"]["max"] - FEATURE_RANGES["Item_Visibility"]["min"]), 0), 100)
    weight_pct = min(max(safe_divide((inputs.item_weight - FEATURE_RANGES["Item_Weight"]["min"]) * 100, FEATURE_RANGES["Item_Weight"]["max"] - FEATURE_RANGES["Item_Weight"]["min"]), 0), 100)

    ui.section_title("Current Forecast", "Where this prediction's inputs sit, and what it implies")
    col1, col2 = st.columns(2)
    with col1:
        ui.chart_card(charts.feature_position_chart(mrp_pct, vis_pct, weight_pct))
    with col2:
        ui.chart_card(charts.demand_revenue_chart(units, revenue))

    result = st.session_state.get("whatif_result")
    if result:
        st.write("")
        ui.section_title("What-If Scenario", "Original forecast vs. your most recent scenario")
        ui.chart_card(charts.scenario_comparison_chart(result.original_units, result.modified_units, result.original_revenue, result.modified_revenue))

    if st.session_state.get("last_inventory_config") is not None:
        inv_config = st.session_state.last_inventory_config
        inv_result = classify_inventory(demand_period_units=units, current_stock=st.session_state.current_stock, config=inv_config)
        st.write("")
        ui.section_title("Inventory Position", "Current stock against the computed reorder point")
        ui.chart_card(charts.inventory_levels_chart(st.session_state.current_stock, inv_result.safety_stock, inv_result.lead_time_demand, inv_result.reorder_point))

    st.write("")
    ui.section_title("Training Dataset Patterns", "Aggregate patterns from the original BigMart training data")
    df = _load_training_data()
    if df is None:
        st.info("data/Train.csv not found — dataset-level charts are skipped. Core prediction functionality is unaffected.")
        return
    c1, c2 = st.columns(2)
    with c1:
        ui.chart_card(charts.outlet_type_sales_chart(df))
    with c2:
        ui.chart_card(charts.item_type_sales_chart(df))


# ---------------------------------------------------------------------------
# About Model
# ---------------------------------------------------------------------------

def render_about_model_page() -> None:
    ui.page_header("Model Card", "About Model", "Facts sourced directly from the training notebook — nothing here is fabricated.")

    ui.kpi_row([
        {"label": "Problem Type", "value": model_info.PROBLEM_TYPE, "accent": ui.ACCENT},
        {"label": "Deployed Model", "value": "LightGBM Regressor", "accent": ui.ACCENT},
    ])

    st.write("")
    st.info(model_info.DEPLOYED_MODEL_NOTE)

    st.write("")
    ui.section_title("Target Variable")
    st.markdown(f"**{model_info.TARGET_VARIABLE}** — {model_info.TARGET_DESCRIPTION}")

    st.write("")
    ui.section_title("Model Comparison", "Test-set metrics from the training notebook")
    comp_df = pd.DataFrame(model_info.MODEL_COMPARISON).rename(columns={"model": "Model", "rmse": "RMSE", "mae": "MAE"})
    st.dataframe(comp_df, hide_index=True, width='stretch')
    st.caption(f"Deployed model (LightGBM) — RMSE: {model_info.DEPLOYED_MODEL_METRICS['rmse']}, MAE: {model_info.DEPLOYED_MODEL_METRICS['mae']}. "
               f"Trained on {model_info.TRAINING_ROWS:,} rows, evaluated on {model_info.TEST_ROWS:,} held-out rows.")

    st.write("")
    ui.section_title("Input Features")
    feat_df = pd.DataFrame(model_info.INPUT_FEATURES, columns=["Feature", "Type", "Notes"])
    st.dataframe(feat_df, hide_index=True, width='stretch')
