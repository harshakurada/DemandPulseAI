"""Sidebar navigation and global, configurable inventory-policy settings."""

from __future__ import annotations

import streamlit as st

from src.inventory_engine import InventoryConfig

PAGES = [
    "Overview",
    "Demand Forecast",
    "Inventory Intelligence",
    "AI Insights",
    "Analytics",
    "About Model",
]


def render_sidebar() -> tuple[str, InventoryConfig]:
    with st.sidebar:
        st.markdown(
            """
            <div class="rdi-brand">
                <div class="rdi-brand-mark">◈</div>
                <div>
                    <div class="rdi-brand-name">DemandPulse AI</div>
                    <div class="rdi-brand-sub">Forecast. Optimize. Perform.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio("Navigate", PAGES, label_visibility="collapsed")

        st.divider()
        with st.expander("Inventory Policy Settings", expanded=False):
            st.caption("These parameters drive the reorder-point calculation on the Inventory Intelligence page.")
            lead_time_days = st.slider("Supplier lead time (days)", 1, 30, 7, key="cfg_lead_time")
            demand_variability = st.slider("Assumed demand variability (CV)", 0.0, 1.0, 0.30, 0.05, key="cfg_variability")
            service_level_z = st.slider("Service level (z-score)", 0.5, 3.0, 1.65, 0.05, key="cfg_zscore",
                                         help="1.65 ≈ 95% service level, 2.33 ≈ 99% service level")
            overstock_multiplier = st.slider("Overstock threshold (× reorder point)", 1.2, 5.0, 2.5, 0.1, key="cfg_overstock")

        st.divider()
        st.caption("Predictions use the trained model exactly as saved in models/best_model.pkl — no retraining, no synthetic outputs.")

    config = InventoryConfig(
        lead_time_days=lead_time_days,
        demand_variability=demand_variability,
        service_level_z=service_level_z,
        overstock_multiplier=overstock_multiplier,
    )
    return page, config
