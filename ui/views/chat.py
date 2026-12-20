"""Chat view with citation cards, gentle refusal banner, and feedback buttons."""

from __future__ import annotations

import html
from typing import Any
import uuid

import httpx
import streamlit as st

from ui.shared import (
    API_BASE_URL,
    IDENTITY_CHANGE_NOTICE,
    clear_auth_state,
    render_citation_card,
    render_refusal_banner,
    reset_chat_for_identity_change,
    submit_feedback,
    submit_query,
)


def _render_feedback_controls(message: dict[str, Any], message_index: int) -> None:
    trace_id = message.get("trace_id")
    if not trace_id:
        return

    feedback_map: dict[str, str] = st.session_state.setdefault("feedback_by_trace", {})
    existing = feedback_map.get(str(trace_id))
    disabled = existing is not None

    col_up, col_down, col_status = st.columns([1, 1, 6])
    with col_up:
        if st.button(
            "Helpful",
            key=f"fb_up_{trace_id}_{message_index}",
            disabled=disabled,
        ):
            try:
                submit_feedback(
                    base_url=API_BASE_URL,
                    trace_id=str(trace_id),
                    rating="up",
                    auth_token=st.session_state.get("auth_token"),
                )
                feedback_map[str(trace_id)] = "up"
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.warning(f"Could not save feedback: {exc}")
    with col_down:
        if st.button(
            "Not helpful",
            key=f"fb_down_{trace_id}_{message_index}",
            disabled=disabled,
        ):
            try:
                submit_feedback(
                    base_url=API_BASE_URL,
                    trace_id=str(trace_id),
                    rating="down",
                    auth_token=st.session_state.get("auth_token"),
                )
                feedback_map[str(trace_id)] = "down"
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.warning(f"Could not save feedback: {exc}")
    with col_status:
        if existing == "up":
            st.caption("Feedback saved: Helpful")
        elif existing == "down":
            st.caption("Feedback saved: Not helpful")


def render_assistant_message(message: dict[str, Any], message_index: int) -> None:
    """Render an assistant response with gentle refusal state, citations, and feedback."""
    refused = bool(message.get("refused", False))
    refusal_reason = message.get("refusal_reason")
    confidence = message.get("confidence")

    if refused:
        render_refusal_banner(refusal_reason, confidence)

    st.markdown(str(message.get("content", "")))

    meta_parts: list[str] = []
    if confidence is not None and not refused:
        meta_parts.append(f"Confidence: {float(confidence):.2f}")
    if message.get("latency_ms") is not None:
        meta_parts.append(f"Latency: {float(message['latency_ms']):.0f} ms")
    if message.get("trace_id"):
        meta_parts.append(f"Trace: `{html.unescape(str(message['trace_id']))}`")
    if meta_parts:
        st.caption(" · ".join(meta_parts))

    citations = message.get("citations") or []
    if citations:
        st.caption("Sources")
        for cite in citations:
            render_citation_card(cite)

    _render_feedback_controls(message, message_index)


def render_chat_page() -> None:
    """Render the main knowledge assistant chat page."""
    st.title("Knowledge Assistant")
    st.caption("Grounded answers from the company knowledge base.")

    identity_notice = st.session_state.pop("identity_change_notice", None)
    if identity_notice:
        st.info(str(identity_notice))

    backend_error = st.session_state.get("backend_error")
    with st.sidebar:
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.session_state.session_id = str(uuid.uuid4())
            st.rerun()

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                render_assistant_message(msg, idx)
            else:
                st.markdown(str(msg["content"]))

    prompt = st.chat_input(
        "Ask a question...",
        disabled=bool(backend_error),
    )
    if not prompt:
        return

    history_payload = [
        {"role": str(m["role"]), "content": str(m["content"])}
        for m in st.session_state.messages
    ]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base..."):
            try:
                result = submit_query(
                    base_url=API_BASE_URL,
                    question=prompt,
                    session_id=st.session_state.session_id,
                    history=history_payload,
                    auth_token=st.session_state.get("auth_token"),
                )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 401 and st.session_state.get("auth_token"):
                    clear_auth_state()
                    reset_chat_for_identity_change()
                    st.session_state["active_identity"] = None
                    st.error("Session expired. Please log in again.")
                    st.info(IDENTITY_CHANGE_NOTICE)
                elif exc.response.status_code == 429:
                    st.error("Too many requests. Please wait and try again.")
                else:
                    st.error(f"Request failed ({exc.response.status_code}).")
                return
            except httpx.TimeoutException:
                st.warning(
                    "The model is slow right now. Please ask the same question again "
                    "in a minute; the answer may already be saved."
                )
                return
            except Exception as exc:  # noqa: BLE001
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
        msg_index = len(st.session_state.messages)
        st.session_state.messages.append(assistant_msg)
        render_assistant_message(assistant_msg, msg_index)
