"""Enterprise UI theme, color palette, and shared Plotly/Streamlit helpers."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

NAVY_DARK = "#0F172A"
NAVY_MID = "#1E293B"
WORKSPACE_BG = "#F8FAFC"
CARD_BG = "#FFFFFF"
BORDER_COLOR = "#E2E8F0"
TEAL = "#0D9488"
BLUE = "#2563EB"
TEXT_PRIMARY = "#0F172A"
TEXT_MUTED = "#475569"

SEVERITY_COLORS: dict[str, str] = {
    "Critical": "#DC2626",
    "High": "#EA580C",
    "Medium": "#D97706",
    "Low": "#0D9488",
}

STATUS_COLORS: dict[str, str] = {
    "Open": "#DC2626",
    "In Progress": "#2563EB",
    "Mitigated": "#0D9488",
    "Accepted": "#64748B",
}


def apply_enterprise_theme() -> None:
    """Inject consistent dark-navy sidebar and light-workspace enterprise CSS."""
    st.markdown(
        f"""
        <style>
        /* Main workspace */
        .stApp {{
            background-color: {WORKSPACE_BG};
            color: {TEXT_PRIMARY};
            font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
        }}
        .block-container {{
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }}

        /* Dark navy sidebar */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {NAVY_DARK} 0%, {NAVY_MID} 100%);
            border-right: 1px solid #334155;
        }}
        section[data-testid="stSidebar"] * {{
            color: #E2E8F0 !important;
        }}
        section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] {{
            border-radius: 8px;
            margin: 2px 6px;
            padding: 6px 10px;
        }}
        section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:hover {{
            background-color: rgba(13, 148, 136, 0.18);
        }}
        section[data-testid="stSidebar"] a[aria-current="page"] {{
            background-color: rgba(13, 148, 136, 0.30);
            border-left: 3px solid {TEAL};
        }}

        /* KPI cards */
        .verity-kpi {{
            background: {CARD_BG};
            border: 1px solid {BORDER_COLOR};
            border-top: 3px solid {TEAL};
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            margin-bottom: 10px;
        }}
        .verity-kpi.blue {{
            border-top-color: {BLUE};
        }}
        .verity-kpi.alert {{
            border-top-color: #DC2626;
        }}
        .verity-kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {TEXT_MUTED};
            margin-bottom: 4px;
        }}
        .verity-kpi-value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {TEXT_PRIMARY};
            line-height: 1.2;
        }}
        .verity-kpi-sub {{
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 4px;
        }}

        /* Header banner */
        .verity-header {{
            border-bottom: 1px solid {BORDER_COLOR};
            padding-bottom: 10px;
            margin-bottom: 18px;
        }}
        .verity-header h1 {{
            font-size: 1.75rem;
            font-weight: 700;
            color: {NAVY_DARK};
            margin: 0;
        }}
        .verity-header p {{
            color: {TEXT_MUTED};
            margin: 4px 0 0 0;
            font-size: 0.95rem;
        }}

        /* Severity badges */
        .verity-badge {{
            display: inline-block;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            color: #FFFFFF;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent enterprise page header."""
    st.markdown(
        f"""
        <div class="verity-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    *,
    accent: str = "teal",
) -> None:
    """Render a crisp KPI metric card with optional teal, blue, or alert accent."""
    cls = "verity-kpi"
    if accent == "blue":
        cls += " blue"
    elif accent == "alert":
        cls += " alert"
    sub_html = f'<div class="verity-kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="verity-kpi-label">{label}</div>
            <div class="verity-kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def severity_badge_html(level: str) -> str:
    """Return an inline HTML badge colored by risk severity."""
    color = SEVERITY_COLORS.get(level, "#64748B")
    return f'<span class="verity-badge" style="background:{color};">{level}</span>'


def style_plotly_fig(fig: go.Figure, title: str = "", height: int = 330) -> go.Figure:
    """Apply consistent light enterprise styling to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=TEXT_PRIMARY), x=0.01) if title else None,
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT_PRIMARY, size=12),
        height=height,
        margin=dict(l=24, r=20, t=44 if title else 24, b=32),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER_COLOR)
    fig.update_yaxes(gridcolor="#E2E8F0", zerolinecolor=BORDER_COLOR)
    return fig


def fmt_pct(value: Any) -> str:
    """Format a 0..1 float as percentage or return 'No data'."""
    if isinstance(value, (int, float)):
        return f"{value:.1%}"
    return "No data"
