"""Streamlit chat UI for the Enterprise Knowledge Assistant."""

from __future__ import annotations

import os
import uuid
from typing import Any

import httpx
import streamlit as st

API_BASE_URL: str = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")


def fetch_roles(base_url: str = API_BASE_URL) -> dict[str, list[str]]:
    """Fetch configured roles and their access levels from GET /roles."""
    response = httpx.get(f"{base_url}/roles", timeout=10.0)
    response.raise_for_status()
    payload = response.json()
    roles = payload.get("roles", {})
    if not isinstance(roles, dict) or not roles:
        raise ValueError("API /roles returned an empty or invalid role mapping.")
    return {str(k): [str(lvl) for lvl in v] for k, v in roles.items()}


def submit_query(
    *,
    base_url: str,
    question: str,
    role: str,
    session_id: str,
    history: list[dict[str, str]],
) -> dict[str, Any]:
    """Send a question to POST /query and return the JSON AnswerResponse."""
    response = httpx.post(
        f"{base_url}/query",
        json={
            "question": question,
            "role": role,
            "session_id": session_id,
            "history": history,
        },
        timeout=60.0,
    )
    response.raise_for_status()
    return dict(response.json())


def render_assistant_message(message: dict[str, Any]) -> None:
    """Render an assistant response with refusal state and expandable citations."""
    refused = bool(message.get("refused", False))
    refusal_reason = message.get("refusal_reason")
    confidence = message.get("confidence")

    if refused:
        reason_label = refusal_reason or "insufficient_context"
        conf_suffix = (
            f" (confidence: {float(confidence):.2f})"
            if confidence is not None
            else ""
        )
        st.warning(f"**Refused** — `{reason_label}`{conf_suffix}")

    st.markdown(str(message.get("content", "")))

    meta_parts: list[str] = []
    if confidence is not None and not refused:
        meta_parts.append(f"Confidence: {float(confidence):.2f}")
    if message.get("latency_ms") is not None:
        meta_parts.append(f"Latency: {float(message['latency_ms']):.0f} ms")
    if message.get("trace_id"):
        meta_parts.append(f"Trace: `{message['trace_id']}`")
    if meta_parts:
        st.caption(" · ".join(meta_parts))

    citations = message.get("citations") or []
    for cite in citations:
        idx = cite.get("index", "?")
        source = cite.get("source", "unknown")
        section = cite.get("section") or "General"
        with st.expander(f"[{idx}] {source} — {section}"):
            st.markdown(f"**Source:** `{source}`")
            st.markdown(f"**Section:** {section}")
            if cite.get("page") is not None:
                st.markdown(f"**Page:** {cite['page']}")
            st.markdown(f"**Snippet:**\n> {cite.get('snippet', '')}")


def main() -> None:
    """Run the Streamlit chat interface."""
    st.set_page_config(page_title="Enterprise Knowledge Assistant", layout="centered")
    st.title("Enterprise Knowledge Assistant")

    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []

    roles_map: dict[str, list[str]] = {}
    backend_error: str | None = None
    try:
        roles_map = fetch_roles(API_BASE_URL)
    except Exception as exc:  # noqa: BLE001 — display friendly UI banner on backend outage
        backend_error = f"Unable to connect to API at {API_BASE_URL}: {exc}"

    with st.sidebar:
        st.header("Session Settings")
        if backend_error:
            st.error(backend_error)
            selected_role = ""
        else:
            role_names = list(roles_map.keys())
            selected_role = st.selectbox("Role", options=role_names, index=0)
            allowed = ", ".join(roles_map.get(selected_role, []))
            st.caption(f"Allowed access levels: `{allowed}`")

        if st.button("Clear chat"):
            st.session_state.messages = []
            st.session_state.session_id = str(uuid.uuid4())
            st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                render_assistant_message(msg)
            else:
                st.markdown(str(msg["content"]))

    prompt = st.chat_input(
        "Ask a question about the knowledge base...",
        disabled=bool(backend_error or not selected_role),
    )
    if not prompt:
        return

    history_payload = [
        {"role": str(m["role"]), "content": str(m["content"])}
        for m in st.session_state.messages
    ]
    user_msg = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_msg)
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base..."):
            try:
                result = submit_query(
                    base_url=API_BASE_URL,
                    question=prompt,
                    role=selected_role,
                    session_id=st.session_state.session_id,
                    history=history_payload,
                )
            except Exception as exc:  # noqa: BLE001 — show request errors in chat
                st.error(f"Request failed: {exc}")
                return

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": result.get("answer", ""),
            "citations": result.get("citations", []),
            "refused": result.get("refused", False),
            "refusal_reason": result.get("refusal_reason"),
            "confidence": result.get("confidence"),
            "trace_id": result.get("trace_id"),
            "latency_ms": result.get("latency_ms"),
        }
        render_assistant_message(assistant_msg)
        st.session_state.messages.append(assistant_msg)


if __name__ == "__main__":
    main()
