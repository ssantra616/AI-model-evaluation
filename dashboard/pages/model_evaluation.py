"""Model Evaluation page connected to the Verity AI FastAPI backend."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.api_client import ApiClientError, DEFAULT_API_URL, VerityApiClient
from dashboard.data_service import EVALUATION_CATEGORY_OPTIONS
from dashboard.theme import fmt_pct, render_kpi_card, render_page_header


def _client() -> VerityApiClient:
    return VerityApiClient(
        base_url=st.session_state.get("api_base_url", DEFAULT_API_URL),
        token=st.session_state.get("auth_token"),
    )


def render() -> None:
    """Render the API-backed Model Evaluation page."""
    render_page_header(
        "Model Evaluation",
        "Trigger evaluation runs and persist findings through the FastAPI backend.",
    )

    client = _client()
    if not client.token:
        st.info("Sign in via the sidebar to run or inspect model evaluations.")
        return

    try:
        datasets = client.list_datasets()
        models_payload = client.list_models()
        models = models_payload.get("models", [])
    except ApiClientError as exc:
        st.warning(str(exc))
        return

    if not datasets or not models:
        st.warning("No datasets or models are currently available from the API.")
        return

    user_role = st.session_state.get("auth_user", {}).get("role", "Viewer")
    can_run = user_role in {"Administrator", "Evaluator"}

    with st.container(border=True):
        col1, col2 = st.columns(2)
        with col1:
            selected_dataset = st.selectbox("Evaluation Dataset", options=datasets)
            selected_model = st.selectbox("Model", options=models)
            model_version = st.text_input("Model Version Label", value="1.0.0-synthetic")
        with col2:
            selected_categories = st.multiselect(
                "Evaluation Categories",
                options=list(EVALUATION_CATEGORY_OPTIONS),
                default=["accuracy", "hallucination", "fairness", "bias", "safety", "robustness"],
            )
            include_llm_judge = st.checkbox(
                "Include optional LLM-as-judge checks (DeepEval)",
                value=False,
                help="Skips cleanly if DeepEval or judge credentials are not configured.",
            )

        if not can_run:
            st.caption(
                f"Your role (`{user_role}`) has read-only access. "
                "Evaluator or Administrator role is required to start runs."
            )
        run_clicked = st.button("Run Evaluation", type="primary", disabled=not can_run)

    if run_clicked:
        if not selected_categories:
            st.error("Select at least one evaluation category before running.")
            return
        try:
            with st.spinner("Running evaluation & governance pipeline via FastAPI..."):
                outcome = client.run_evaluation(
                    dataset_filename=selected_dataset,
                    model_name=selected_model,
                    model_version=model_version.strip() or "unspecified",
                    categories=selected_categories,
                    include_llm_judge=include_llm_judge,
                )
            st.session_state["last_api_eval"] = outcome
            st.success(f"Evaluation completed — Run ID `{outcome['run_id']}`.")
        except ApiClientError as exc:
            st.error(str(exc))
            return

    outcome = st.session_state.get("last_api_eval")
    if outcome is None:
        st.info("Select parameters above and click **Run Evaluation**, or inspect previous runs below.")
    else:
        ev_sum = outcome["summary"]
        st.markdown(f"### Latest Run `{outcome['run_id']}`")
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Completed", str(ev_sum["completed_count"]), f"Total: {ev_sum['total_evaluations']}", accent="blue")
        with k2:
            render_kpi_card("Passed", str(ev_sum["passed_count"]), fmt_pct(ev_sum["overall_pass_rate"]), accent="teal")
        with k3:
            render_kpi_card("Failed", str(ev_sum["failed_count"]), f"{outcome['risk_count']} risk finding(s)", accent="alert" if ev_sum["failed_count"] else "teal")
        with k4:
            render_kpi_card("Skipped / Errors", f"{ev_sum['skipped_count']} / {ev_sum['error_count']}", "Excluded from pass rate", accent="blue")

        results_df = pd.DataFrame(outcome["results"])
        if not results_df.empty:
            cols = ["test_id", "metric", "evaluation_mode", "method", "score", "passed", "threshold", "status", "explanation"]
            st.dataframe(results_df[cols], width="stretch", hide_index=True)

    st.markdown("### Evaluation History")
    try:
        runs = client.list_evaluations()
        if runs:
            hist_rows = [
                {
                    "run_id": r["run_id"],
                    "model_name": r["model_name"],
                    "model_version": r["model_version"],
                    "dataset_source": r["dataset_source"],
                    "completed": r["summary"].get("completed_count", 0),
                    "passed": r["summary"].get("passed_count", 0),
                    "failed": r["summary"].get("failed_count", 0),
                    "pass_rate": fmt_pct(r["summary"].get("overall_pass_rate")),
                    "generated_at_utc": r["generated_at_utc"],
                }
                for r in runs
            ]
            st.dataframe(pd.DataFrame(hist_rows), width="stretch", hide_index=True)
        else:
            st.caption("No persisted evaluation runs found.")
    except ApiClientError as exc:
        st.warning(str(exc))


if __name__ == "__main__":
    render()
