"""Operational telemetry dashboard page (authorized via /auth/me can_view_dashboard)."""

from __future__ import annotations

import httpx
import streamlit as st

from ui.shared import API_BASE_URL, clear_auth_state, fetch_metrics_summary


def render_dashboard_page() -> None:
    """Render aggregated traces, latencies, refusal breakdown, and feedback metrics."""
    st.title("Operations Dashboard")
    st.caption("Live request telemetry, refusal breakdown, and user feedback.")

    token = st.session_state.get("auth_token")
    if not token or not st.session_state.get("can_view_dashboard"):
        st.warning("Dashboard access requires an authorized manager or HR administrator session.")
        return

    try:
        summary = fetch_metrics_summary(base_url=API_BASE_URL, auth_token=token)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 401:
            clear_auth_state()
            st.error("Session expired. Please sign in again.")
        elif exc.response.status_code == 403:
            st.error("Your current role does not have dashboard permissions.")
        else:
            st.error(f"Could not load metrics ({exc.response.status_code}).")
        return
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load metrics: {exc}")
        return

    if st.button("Refresh"):
        st.rerun()

    request_count = int(summary.get("request_count", 0))
    if request_count == 0:
        st.info("No query traces recorded yet. Submit questions in Chat to populate metrics.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Requests", request_count)
    c2.metric("Refusal Rate", f"{float(summary.get('refusal_rate', 0.0)):.1%}")
    c3.metric("Guardrail Block Rate", f"{float(summary.get('guardrail_block_rate', 0.0)):.1%}")

    c4, c5, c6 = st.columns(3)
    c4.metric("LLM Cache Hit Rate", f"{float(summary.get('cache_hit_rate', 0.0)):.1%}")
    avg_tokens = summary.get("avg_tokens")
    c5.metric("Avg Tokens", f"{avg_tokens:.1f}" if avg_tokens is not None else "N/A")
    thumbs = summary.get("thumbs_up_ratio")
    fb_count = int(summary.get("feedback_count", 0))
    thumbs_label = f"{thumbs:.1%} ({fb_count})" if thumbs is not None else f"N/A ({fb_count})"
    c6.metric("Thumbs-Up Ratio", thumbs_label)

    stage_latencies = summary.get("stage_latencies") or {}
    if stage_latencies:
        st.subheader("Stage Latencies (ms)")
        stage_rows = [
            {
                "Stage": stage,
                "p50 (ms)": stats["p50_ms"],
                "p95 (ms)": stats["p95_ms"],
                "Count": stats["count"],
            }
            for stage, stats in stage_latencies.items()
        ]
        chart_data = {
            row["Stage"]: {"p50 (ms)": row["p50 (ms)"], "p95 (ms)": row["p95 (ms)"]}
            for row in stage_rows
        }
        st.bar_chart(chart_data)
        st.table(stage_rows)

    refusals = summary.get("refusals_by_reason") or {}
    if refusals:
        st.subheader("Refusals by Reason")
        st.bar_chart({"Count": refusals})
        st.table(
            [{"Reason": reason, "Count": count} for reason, count in refusals.items()]
        )

    traces = summary.get("last_20_traces") or []
    st.subheader("Recent Traces (Last 20)")
    if traces:
        st.table(
            [
                {
                    "Trace ID": row["trace_id"],
                    "Timestamp": row["timestamp"],
                    "Role": row["role"],
                    "Refusal Reason": row.get("refusal_reason") or "-",
                    "Latency (ms)": row["latency_ms"],
                }
                for row in traces
            ]
        )
    else:
        st.info("No recent traces recorded.")
