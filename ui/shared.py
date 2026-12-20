"""Shared API helpers, session state management, and cream/beige styling for Streamlit UI."""

from __future__ import annotations

import html
import os
from typing import Any
import uuid

import httpx
import streamlit as st

API_BASE_URL: str = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
API_TIMEOUT: httpx.Timeout = httpx.Timeout(timeout=180.0, connect=10.0)
QUERY_TIMEOUT_SECONDS: float = 180.0
IDENTITY_CHANGE_NOTICE: str = "Chat cleared because your access level changed."

_THEME_CSS = """
<style>
.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}
h1, h2, h3 {
    letter-spacing: -0.01em;
    font-weight: 600;
}
.role-badge {
    display: inline-block;
    background-color: #E4D7C3;
    color: #3B3229;
    border: 1px solid #C9BDAC;
    border-radius: 999px;
    padding: 0.25rem 0.75rem;
    font-size: 0.85rem;
    margin-bottom: 0.65rem;
}
.refusal-banner {
    background-color: #F2DFD5;
    border: 1px solid #C98A74;
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin: 0.65rem 0 0.9rem 0;
    color: #5C2E20;
    font-size: 0.95rem;
}
.citation-card {
    background-color: #F3EBDC;
    border: 1px solid #C9BDAC;
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin: 0.55rem 0;
}
.citation-meta {
    color: #786B5D;
    font-size: 0.82rem;
    margin-bottom: 0.35rem;
}
.citation-snippet {
    color: #3B3229;
    font-size: 0.94rem;
    line-height: 1.5;
}
</style>
"""


def inject_cream_theme() -> None:
    """Apply minimal cream and beige styling with generous spacing."""
    st.markdown(_THEME_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def warm_up_backend(base_url: str) -> bool:
    """Ping /health once at UI startup without triggering LLM generation."""
    try:
        health = httpx.get(f"{base_url}/health", timeout=API_TIMEOUT)
        health.raise_for_status()
        return True
    except Exception:  # noqa: BLE001 — warm-up should never block UI rendering
        return False


def fetch_auth_me(
    base_url: str = API_BASE_URL, auth_token: str | None = None
) -> dict[str, Any]:
    """Fetch current identity, role, and can_view_dashboard flag from GET /auth/me."""
    headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
    response = httpx.get(f"{base_url}/auth/me", headers=headers, timeout=API_TIMEOUT)
    response.raise_for_status()
    return dict(response.json())


def login_user(
    *, base_url: str, username: str, password: str
) -> dict[str, Any]:
    """Authenticate against POST /auth/login and return TokenResponse JSON."""
    response = httpx.post(
        f"{base_url}/auth/login",
        json={"username": username, "password": password},
        timeout=API_TIMEOUT,
    )
    response.raise_for_status()
    return dict(response.json())


def submit_query(
    *,
    base_url: str,
    question: str,
    session_id: str,
    history: list[dict[str, str]],
    auth_token: str | None = None,
) -> dict[str, Any]:
    """Send a question to POST /query with optional Bearer token."""
    headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
    response = httpx.post(
        f"{base_url}/query",
        headers=headers,
        json={
            "question": question,
            "session_id": session_id,
            "history": history,
        },
        timeout=API_TIMEOUT,
    )
    response.raise_for_status()
    return dict(response.json())


def submit_feedback(
    *,
    base_url: str,
    trace_id: str,
    rating: str,
    comment: str | None = None,
    auth_token: str | None = None,
) -> dict[str, Any]:
    """Submit thumbs-up/down feedback for a trace_id to POST /feedback."""
    headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
    response = httpx.post(
        f"{base_url}/feedback",
        headers=headers,
        json={"trace_id": trace_id, "rating": rating, "comment": comment},
        timeout=API_TIMEOUT,
    )
    response.raise_for_status()
    return dict(response.json())


def fetch_metrics_summary(
    *, base_url: str = API_BASE_URL, auth_token: str | None = None
) -> dict[str, Any]:
    """Fetch operational telemetry summary from GET /metrics-summary."""
    headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
    response = httpx.get(f"{base_url}/metrics-summary", headers=headers, timeout=API_TIMEOUT)
    response.raise_for_status()
    return dict(response.json())


def clear_auth_state() -> None:
    """Clear stored authentication session state."""
    st.session_state.auth_token = None
    st.session_state.auth_username = None
    st.session_state.auth_role = None
    st.session_state.can_view_dashboard = False


def reset_chat_for_identity_change() -> str:
    """Clear chat state, cached answers, feedback, and rewrite history; rotate session_id."""
    st.session_state["messages"] = []
    st.session_state["cached_answers"] = {}
    st.session_state["feedback_by_trace"] = {}
    st.session_state["rewrite_history"] = []
    st.session_state.pop("history", None)
    new_session_id = str(uuid.uuid4())
    st.session_state["session_id"] = new_session_id
    st.session_state["identity_change_notice"] = IDENTITY_CHANGE_NOTICE
    return new_session_id


def render_citation_card(cite: dict[str, Any]) -> None:
    """Render a soft-beige citation card with muted source/section header."""
    idx = html.escape(str(cite.get("index", "?")))
    source = html.escape(str(cite.get("source", "unknown")))
    section = html.escape(str(cite.get("section") or "General"))
    page = cite.get("page")
    page_part = f" · Page {html.escape(str(page))}" if page is not None else ""
    snippet = html.escape(str(cite.get("snippet", "")))
    st.markdown(
        (
            '<div class="citation-card">'
            f'<div class="citation-meta">[{idx}] {source} · {section}{page_part}</div>'
            f'<div class="citation-snippet">{snippet}</div>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def render_refusal_banner(reason: str | None, confidence: float | None) -> None:
    """Render a gentle muted terracotta refusal notice."""
    label = html.escape(str(reason or "insufficient_context"))
    conf_text = (
        f" (confidence: {float(confidence):.2f})" if confidence is not None else ""
    )
    st.markdown(
        f'<div class="refusal-banner"><strong>Unable to answer</strong> — {label}{conf_text}</div>',
        unsafe_allow_html=True,
    )
