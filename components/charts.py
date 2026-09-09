"""Plotly chart builders. Each function returns a figure with a clear business purpose —
no chart here exists purely for decoration."""

from __future__ import annotations

import copy

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

ACCENT = "#4F46E5"
PALETTE = ["#4F46E5", "#0EA5E9", "#F59E0B", "#DC2626", "#16A34A"]

_rdi_template = copy.deepcopy(pio.templates["plotly_white"])
_rdi_template.layout.font = dict(family="Inter, -apple-system, Segoe UI, sans-serif", color="#0F172A", size=13)
_rdi_template.layout.title.font = dict(family="Inter, -apple-system, Segoe UI, sans-serif", color="#0F172A", size=15)
_rdi_template.layout.paper_bgcolor = "rgba(0,0,0,0)"
_rdi_template.layout.plot_bgcolor = "rgba(0,0,0,0)"
_rdi_template.layout.legend = dict(font=dict(size=12))
pio.templates["rdi"] = _rdi_template

TEMPLATE = "rdi"


def feature_position_chart(mrp_pct: float, vis_pct: float, weight_pct: float) -> go.Figure:
    """Where each input sits within its observed training range (0-100%)."""
    df = pd.DataFrame({
        "Feature": ["Item MRP", "Item Visibility", "Item Weight"],
        "Percentile": [mrp_pct, vis_pct, weight_pct],
    })
    fig = px.bar(
        df, x="Percentile", y="Feature", orientation="h",
        range_x=[0, 100], text="Percentile", template=TEMPLATE,
        color_discrete_sequence=[ACCENT],
    )
    fig.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
    fig.update_layout(
        title="Input Position Within Observed Product Range",
        xaxis_title="Percentile of training range",
        yaxis_title="",
        margin=dict(l=10, r=10, t=50, b=10),
        height=260,
    )
    return fig


def demand_revenue_chart(estimated_units: float, revenue: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=["Estimated Units"], y=[estimated_units], name="Units", marker_color=ACCENT, yaxis="y"))
    fig.add_trace(go.Bar(x=["Estimated Revenue"], y=[revenue], name="Revenue", marker_color=PALETTE[1], yaxis="y2"))
    fig.update_layout(
        template=TEMPLATE,
        title="Predicted Demand vs Estimated Revenue",
        yaxis=dict(title="Units"),
        yaxis2=dict(title="Revenue", overlaying="y", side="right"),
        margin=dict(l=10, r=10, t=50, b=10),
        height=320,
        showlegend=False,
    )
    return fig


def scenario_comparison_chart(original_units, modified_units, original_revenue, modified_revenue) -> go.Figure:
    df = pd.DataFrame({
        "Scenario": ["Original", "New Scenario", "Original", "New Scenario"],
        "Metric": ["Units", "Units", "Revenue", "Revenue"],
        "Value": [original_units, modified_units, original_revenue, modified_revenue],
    })
    fig = px.bar(
        df, x="Metric", y="Value", color="Scenario", barmode="group",
        template=TEMPLATE, color_discrete_sequence=[PALETTE[2], ACCENT],
    )
    fig.update_layout(
        title="Scenario Comparison — Original vs What-If",
        margin=dict(l=10, r=10, t=50, b=10),
        height=340,
    )
    return fig


def inventory_levels_chart(current_stock, safety_stock, lead_time_demand, reorder_point) -> go.Figure:
    df = pd.DataFrame({
        "Metric": ["Current Stock", "Lead-Time Demand", "Safety Stock", "Reorder Point"],
        "Units": [current_stock, lead_time_demand, safety_stock, reorder_point],
    })
    colors = [ACCENT if m != "Current Stock" else PALETTE[3] for m in df["Metric"]]
    fig = px.bar(
        df, x="Metric", y="Units", text="Units", template=TEMPLATE,
        color="Metric", color_discrete_sequence=PALETTE,
    )
    fig.update_traces(texttemplate="%{text:.0f}", textposition="outside")
    fig.update_layout(
        title="Inventory Level vs Reorder Point",
        showlegend=False,
        margin=dict(l=10, r=10, t=50, b=10),
        height=340,
    )
    return fig


def sensitivity_chart(points_df: pd.DataFrame) -> go.Figure:
    """points_df columns: feature, delta_pct, predicted_revenue."""
    label_map = {"item_mrp": "Item MRP", "item_visibility": "Item Visibility", "item_weight": "Item Weight"}
    df = points_df.copy()
    df["Feature"] = df["feature"].map(label_map)
    fig = px.line(
        df, x="delta_pct", y="predicted_revenue", color="Feature", markers=True,
        template=TEMPLATE, color_discrete_sequence=PALETTE,
    )
    fig.update_layout(
        title="Scenario-Based Input Sensitivity (not model feature importance)",
        xaxis_title="Change applied to input (%)",
        yaxis_title="Predicted Sales Value",
        margin=dict(l=10, r=10, t=50, b=10),
        height=380,
    )
    return fig


def outlet_type_sales_chart(df: pd.DataFrame) -> go.Figure:
    grouped = df.groupby("Outlet_Type")["Item_Outlet_Sales"].mean().reset_index()
    fig = px.bar(
        grouped, x="Outlet_Type", y="Item_Outlet_Sales", template=TEMPLATE,
        color_discrete_sequence=[ACCENT], text_auto=".0f",
    )
    fig.update_layout(title="Average Sales by Outlet Type (training data)", margin=dict(l=10, r=10, t=50, b=10), height=340)
    return fig


def item_type_sales_chart(df: pd.DataFrame) -> go.Figure:
    grouped = df.groupby("Item_Type")["Item_Outlet_Sales"].mean().sort_values(ascending=False).reset_index()
    fig = px.bar(
        grouped, x="Item_Type", y="Item_Outlet_Sales", template=TEMPLATE,
        color_discrete_sequence=[PALETTE[1]], text_auto=".0f",
    )
    fig.update_layout(
        title="Average Sales by Item Type (training data)",
        xaxis_tickangle=-40,
        margin=dict(l=10, r=10, t=50, b=10),
        height=380,
    )
    return fig
