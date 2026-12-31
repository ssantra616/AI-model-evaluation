"""Verity AI — Enterprise Evaluation & Governance Dashboard (API-connected)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import plotly.express as px
import streamlit as st

from dashboard.api_client import ApiClientError, DEFAULT_API_URL, VerityApiClient
from dashboard.data_service import DashboardSnapshot, compute_executive_metrics
from dashboard.pages import (
    governance,
    model_comparison,
    model_evaluation,
    reports,
    risk_management,
)
from dashboard.theme import (
    BLUE,
    SEVERITY_COLORS,
    STATUS_COLORS,
    TEAL,
    apply_enterprise_theme,
    fmt_pct,
    render_kpi_card,
    render_page_header,
    style_plotly_fig,
)


def get_api_client() -> VerityApiClient:
    """Return a ``VerityApiClient`` bound to the current Streamlit session."""
    base_url = st.session_state.get("api_base_url", DEFAULT_API_URL)
    token = st.session_state.get("auth_token")
    return VerityApiClient(base_url=base_url, token=token)


def fetch_api_snapshot(client: VerityApiClient) -> DashboardSnapshot | None:
    """Build a ``DashboardSnapshot`` from FastAPI endpoints."""
    runs = client.list_evaluations()
    results = []
    for run in runs:
        detail = client.get_evaluation(str(run["run_id"]))
        results.extend(detail.get("results", []))
    risk_payload = client.list_risks()
    return DashboardSnapshot(
        db_path=PROJECT_ROOT / "data" / "verity_ai.db",
        db_exists=True,
        runs=runs,
        results=results,
        risks=risk_payload.get("risks", []),
        recommendations=risk_payload.get("recommendations", []),
        threshold_configs=[],
    )


def render_executive_overview() -> None:
    """Render the Executive Overview page strictly from FastAPI data."""
    render_page_header(
        "Executive Overview",
        "Real-time trust posture, evaluation coverage, and open AI risks fetched via FastAPI.",
    )

    client = get_api_client()
    if not client.token:
        st.info("Sign in using the sidebar **Authentication** panel to view evaluation and governance data.")
        return

    try:
        snapshot = fetch_api_snapshot(client)
    except ApiClientError as exc:
        st.warning(str(exc))
        return

    if not snapshot or not snapshot.runs:
        st.info(
            "No persisted evaluation runs were returned by the API yet. "
            "Open **Model Evaluation** to run and save an evaluation."
        )
        return

    metrics = compute_executive_metrics(snapshot)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Models Evaluated",
            str(metrics["models_evaluated_count"]),
            ", ".join(metrics["models_evaluated"]) or "None",
            accent="blue",
        )
    with c2:
        render_kpi_card(
            "Evaluation Runs",
            str(metrics["evaluation_runs_count"]),
            f"{metrics['total_results_count']} total results recorded",
            accent="blue",
        )
    with c3:
        render_kpi_card(
            "Accuracy Pass Rate",
            fmt_pct(metrics["accuracy_pass_rate"]),
            f"n={metrics['accuracy_sample_size']} completed test(s)",
            accent="teal",
        )
    with c4:
        render_kpi_card(
            "Hallucination Rate",
            fmt_pct(metrics["hallucination_rate"]),
            f"n={metrics['hallucination_sample_size']} groundedness check(s)",
            accent="alert" if (metrics["hallucination_rate"] or 0) > 0.05 else "teal",
        )

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        render_kpi_card(
            "Fairness Findings",
            str(metrics["fairness_findings_count"]),
            "Includes exploratory / small-sample signals",
            accent="blue",
        )
    with c6:
        render_kpi_card(
            "Safety Pass Rate",
            fmt_pct(metrics["safety_pass_rate"]),
            f"n={metrics['safety_sample_size']} harmful/privacy/security test(s)",
            accent="alert" if (metrics["safety_pass_rate"] or 0) < 1.0 else "teal",
        )
    with c7:
        render_kpi_card(
            "Open Risks",
            str(metrics["open_risks_count"]),
            f"{metrics['mitigated_risks_count']} mitigated of {metrics['total_risks_count']} total",
            accent="alert" if metrics["open_risks_count"] > 0 else "teal",
        )
    with c8:
        render_kpi_card(
            "Robustness Pass Rate",
            fmt_pct(metrics["robustness_pass_rate"]),
            f"n={metrics['robustness_sample_size']} consistency check(s)",
            accent="teal",
        )

    st.markdown("### Risk Distribution")
    chart_left, chart_right = st.columns(2)
    level_df = metrics["risk_by_level_df"]
    with chart_left:
        if not level_df.empty and level_df["count"].sum() > 0:
            fig_lvl = px.bar(
                level_df,
                x="risk_level",
                y="count",
                color="risk_level",
                color_discrete_map=SEVERITY_COLORS,
                text="count",
            )
            fig_lvl.update_traces(textposition="outside")
            fig_lvl.update_layout(showlegend=False, xaxis_title="Risk Level", yaxis_title="Findings")
            st.plotly_chart(style_plotly_fig(fig_lvl, "Risks by Severity Level"), width="stretch")
        else:
            st.info("No risk findings recorded yet.")

    cat_df = metrics["risk_by_category_df"]
    with chart_right:
        if not cat_df.empty:
            fig_cat = px.bar(
                cat_df,
                x="count",
                y="risk_category",
                orientation="h",
                color_discrete_sequence=[BLUE],
                text="count",
            )
            fig_cat.update_traces(textposition="outside")
            fig_cat.update_layout(
                yaxis=dict(categoryorder="total ascending"),
                xaxis_title="Findings",
                yaxis_title="Category",
            )
            st.plotly_chart(style_plotly_fig(fig_cat, "Risks by Category"), width="stretch")
        else:
            st.info("No categorized risk findings recorded yet.")

    status_col, activity_col = st.columns([1, 2])
    with status_col:
        status_df = metrics["risk_by_status_df"]
        if not status_df.empty:
            fig_status = px.pie(
                status_df,
                names="status",
                values="count",
                hole=0.55,
                color="status",
                color_discrete_map=STATUS_COLORS,
            )
            st.plotly_chart(
                style_plotly_fig(fig_status, "Risk Status Breakdown", height=300),
                width="stretch",
            )
        else:
            st.info("No risk status records available.")

    with activity_col:
        st.markdown("#### Recent Evaluation Activity")
        recent_df = metrics["recent_runs_df"]
        if not recent_df.empty:
            display_df = recent_df.copy()
            display_df["pass_rate"] = display_df["pass_rate"].apply(fmt_pct)
            st.dataframe(display_df, width="stretch", hide_index=True)
        else:
            st.info("No recent evaluation runs.")

    st.caption(
        "All metrics are retrieved via the authenticated Verity AI FastAPI backend. "
        "Failed automated tests represent risk signals requiring human review, not confirmed harm."
    )


def _render_sidebar_auth() -> None:
    st.markdown(
        """
        <div style="padding: 6px 4px 12px 4px; border-bottom: 1px solid #334155; margin-bottom: 10px;">
            <div style="font-size: 1.25rem; font-weight: 700; color: #FFFFFF;">Verity AI</div>
            <div style="font-size: 0.78rem; color: #94A3B8; margin-top: 2px;">
                Model Evaluation &amp; Governance
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    api_url = st.text_input(
        "API URL",
        value=st.session_state.get("api_base_url", DEFAULT_API_URL),
        key="sidebar_api_url_input",
    ).rstrip("/")
    st.session_state["api_base_url"] = api_url

    health_client = VerityApiClient(base_url=api_url, timeout=2.0)
    try:
        health_client.health()
        st.markdown(
            f"<div style='font-size:0.78rem; color:#2DD4BF;'>● API Connected</div>",
            unsafe_allow_html=True,
        )
    except ApiClientError:
        st.markdown(
            "<div style='font-size:0.78rem; color:#F87171;'>● API Unreachable</div>",
            unsafe_allow_html=True,
        )

    st.markdown("#### Authentication")
    if st.session_state.get("auth_token"):
        user = st.session_state.get("auth_user", {})
        st.markdown(
            f"<div style='font-size:0.82rem; margin-bottom:6px;'>"
            f"Signed in as <b>{user.get('username', 'user')}</b><br>"
            f"Role: <b>{user.get('role', 'Viewer')}</b></div>",
            unsafe_allow_html=True,
        )
        if st.button("Sign Out", width="stretch"):
            st.session_state.pop("auth_token", None)
            st.session_state.pop("auth_user", None)
            st.rerun()
    else:
        with st.form("sidebar_login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            login_btn = st.form_submit_button("Sign In", width="stretch")
        if login_btn:
            try:
                token_data = health_client.login(username.strip(), password)
                st.session_state["auth_token"] = token_data["access_token"]
                st.session_state["auth_user"] = {
                    "user_id": token_data["user_id"],
                    "username": token_data["username"],
                    "role": token_data["role"],
                }
                st.rerun()
            except ApiClientError as exc:
                st.error(str(exc))


def main() -> None:
    """Configure Verity AI navigation shell and sidebar auth panel."""
    st.set_page_config(
        page_title="Verity AI — Evaluation & Governance",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_enterprise_theme()

    pages = [
        st.Page(render_executive_overview, title="Executive Overview", icon="📊", default=True, url_path="overview"),
        st.Page(model_evaluation.render, title="Model Evaluation", icon="🧪", url_path="model-evaluation"),
        st.Page(model_comparison.render, title="Model Comparison", icon="⚖️", url_path="model-comparison"),
        st.Page(risk_management.render, title="Risk Management", icon="⚠️", url_path="risk-management"),
        st.Page(governance.render, title="Governance & Audit", icon="🏛️", url_path="governance"),
        st.Page(reports.render, title="Reports & Exports", icon="📄", url_path="reports"),
    ]

    nav = st.navigation(pages)

    with st.sidebar:
        _render_sidebar_auth()
        st.markdown("---")
        st.markdown(
            f"<div style='font-size:0.72rem; color:#94A3B8;'>"
            f"Backend: FastAPI REST API<br>"
            f"Accent: <span style='color:{TEAL};'>●</span> Teal / Blue"
            f"</div>",
            unsafe_allow_html=True,
        )

    nav.run()


if __name__ == "__main__":
    main()
