"""
Retail Demand Forecasting & Inventory Intelligence System.

Entry point only — page config, global CSS, session-state defaults, and routing
to the page renderers in components/dashboard.py. No prediction or business
logic lives in this file; see src/ and components/.
"""

from pathlib import Path

import streamlit as st

from components import dashboard
from components.sidebar import render_sidebar

st.set_page_config(
    page_title="DemandPulse AI",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS_PATH = Path(__file__).parent / "assets" / "style.css"
if CSS_PATH.exists():
    st.markdown(f"<style>{CSS_PATH.read_text()}</style>", unsafe_allow_html=True)

for key, default in {
    "last_inputs": None,
    "last_revenue": None,
    "last_units": None,
    "current_stock": 0.0,
    "whatif_result": None,
    "last_inventory_status": None,
    "last_inventory_config": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

page, inventory_config = render_sidebar()

PAGE_RENDERERS = {
    "Overview": dashboard.render_overview_page,
    "Demand Forecast": dashboard.render_forecast_page,
    "Inventory Intelligence": lambda: dashboard.render_inventory_page(inventory_config),
    "AI Insights": dashboard.render_ai_insights_page,
    "Analytics": dashboard.render_analytics_page,
    "About Model": dashboard.render_about_model_page,
}

PAGE_RENDERERS[page]()
