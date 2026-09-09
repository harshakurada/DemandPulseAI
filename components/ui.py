"""
Reusable, hand-styled UI building blocks (HTML/CSS, no external component
libraries) used to give the app a consistent, professional look regardless of
which native Streamlit widgets change appearance across versions.
"""

from __future__ import annotations

import html as _html

import streamlit as st

INK = "#0F172A"
MUTED = "#64748B"
ACCENT = "#4F46E5"
ACCENT_SOFT = "#EEF2FF"
BORDER = "#E2E8F0"
SUCCESS = "#16A34A"
SUCCESS_SOFT = "#4ADE80"
WARNING = "#CA8A04"
DANGER = "#DC2626"
NEUTRAL = "#6B7280"

# Consistent tier coloring wherever a Low/Moderate/High level is shown —
# "Low" gets a deliberately soft, gentle green rather than an alarm color.
LEVEL_COLORS = {"Low": SUCCESS_SOFT, "Moderate": WARNING, "High": ACCENT}


def _esc(value) -> str:
    return _html.escape(str(value))


def _compact(html_block: str) -> str:
    """Collapse a multi-line HTML template to one line.

    st.markdown()'s Markdown parser treats a blank line inside a raw HTML
    block as the end of that block — any conditional placeholder (badge,
    subtitle, meta) that resolves to "" leaves a whitespace-only line, which
    then gets re-parsed as an indented code block and shows the remaining
    tags as literal escaped text instead of rendering them.
    """
    return "".join(line.strip() for line in html_block.splitlines())


def page_header(eyebrow: str, title: str, subtitle: str = "", badge: tuple[str, str] | None = None) -> None:
    """eyebrow: small label above the title. badge: (text, color) rendered as a pill on the right."""
    badge_html = ""
    if badge:
        text, color = badge
        badge_html = (
            f'<div class="rdi-badge" style="border-color:{color}40;color:{color};background:{color}14;">'
            f'<span class="rdi-dot" style="background:{color};color:{color};"></span>{_esc(text)}</div>'
        )
    st.markdown(
        _compact(f"""
        <div class="rdi-header">
            <div>
                <div class="rdi-eyebrow">{_esc(eyebrow)}</div>
                <div class="rdi-title">{_esc(title)}</div>
                {f'<div class="rdi-subtitle">{_esc(subtitle)}</div>' if subtitle else ''}
            </div>
            {badge_html}
        </div>
        """),
        unsafe_allow_html=True,
    )


def section_title(title: str, subtitle: str = "") -> None:
    st.markdown(
        _compact(f"""
        <div class="rdi-section-title">
            <div class="rdi-section-title-text">{_esc(title)}</div>
            {f'<div class="rdi-section-title-sub">{_esc(subtitle)}</div>' if subtitle else ''}
        </div>
        """),
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, sublabel: str = "", accent: str = ACCENT, badge: tuple[str, str] | None = None) -> str:
    badge_html = ""
    if badge:
        text, color = badge
        badge_html = f'<span class="rdi-kpi-badge" style="color:{color};background:{color}1a;">{_esc(text)}</span>'
    return _compact(f"""
    <div class="rdi-kpi" style="--kpi-accent:{accent};">
        <div class="rdi-kpi-label-row">
            <div class="rdi-kpi-label">{_esc(label)}</div>
            {badge_html}
        </div>
        <div class="rdi-kpi-value">{_esc(value)}</div>
        {f'<div class="rdi-kpi-sub">{_esc(sublabel)}</div>' if sublabel else ''}
    </div>
    """)


def kpi_row(items: list[dict]) -> None:
    """items: list of {label, value, sublabel?, accent?, badge?}"""
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        with col:
            st.markdown(
                kpi_card(
                    item["label"], item["value"], item.get("sublabel", ""),
                    item.get("accent", ACCENT), item.get("badge"),
                ),
                unsafe_allow_html=True,
            )


def status_banner(status: str, action: str, color: str, meta: str = "") -> None:
    st.markdown(
        _compact(f"""
        <div class="rdi-status" style="--status-color:{color};">
            <div class="rdi-status-top">
                <span class="rdi-status-label">Inventory Status</span>
                {f'<span class="rdi-status-meta">{_esc(meta)}</span>' if meta else ''}
            </div>
            <div class="rdi-status-value">{_esc(status)}</div>
            <div class="rdi-status-action">{_esc(action)}</div>
        </div>
        """),
        unsafe_allow_html=True,
    )


def insight_list(lines: list[str], accent: str = ACCENT) -> None:
    items = "".join(f'<li>{_render_inline_md(line)}</li>' for line in lines)
    st.markdown(
        f'<div class="rdi-card"><ul class="rdi-insight-list" style="--accent:{accent};">{items}</ul></div>',
        unsafe_allow_html=True,
    )


def _render_inline_md(text: str) -> str:
    """Minimal, safe **bold** support for otherwise-escaped text."""
    escaped = _esc(text)
    parts = escaped.split("**")
    out = []
    for i, part in enumerate(parts):
        out.append(f"<strong>{part}</strong>" if i % 2 == 1 else part)
    return "".join(out)


def info_pill(text: str, color: str = ACCENT) -> str:
    return f'<span class="rdi-pill" style="border-color:{color}40;color:{color};background:{color}14;">{_esc(text)}</span>'


def chart_card(fig) -> None:
    """Render a Plotly figure inside a bordered card, matching the rest of the UI."""
    with st.container(border=True):
        st.plotly_chart(fig, width="stretch")
