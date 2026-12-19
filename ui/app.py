"""Streamlit chat UI with JWT authentication for the Enterprise Knowledge Assistant."""

from __future__ import annotations

import os
import uuid
from typing import Any

import httpx
import streamlit as st

API_BASE_URL: str = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
QUERY_TIMEOUT_SECONDS: float = 120.0


@st.cache_resource(show_spinner=False)
def warm_up_backend(base_url: str) -> bool:
    """Ping /health and run a zero-LLM-cost retrieval warm-up once at UI startup."""
    try:
        health = httpx.get(f"{base_url}/health", timeout=10.0)
        health.raise_for_status()
        # Warm embedding model + vector store inside API without triggering LLM generation
        httpx.post(
            f"{base_url}/query",
            json={"question": "__startup_warmup_probe__"},
            timeout=30.0,
        )
        return True
    except Exception:  # noqa: BLE001 — warm-up should never block UI rendering
        return False


def fetch_auth_me(
    base_url: str = API_BASE_URL, auth_token: str | None = None
) -> dict[str, Any]:
    """Fetch current identity and role from GET /auth/me."""
    headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
    response = httpx.get(f"{base_url}/auth/me", headers=headers, timeout=10.0)
    response.raise_for_status()
    return dict(response.json())


def login_user(
    *, base_url: str, username: str, password: str
) -> dict[str, Any]:
    """Authenticate against POST /auth/login and return TokenResponse JSON."""
    response = httpx.post(
        f"{base_url}/auth/login",
        json={"username": username, "password": password},
        timeout=15.0,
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
    headers: dict[str, str] = {}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    response = httpx.post(
        f"{base_url}/query",
        headers=headers,
        json={
            "question": question,
            "session_id": session_id,
            "history": history,
        },
        timeout=QUERY_TIMEOUT_SECONDS,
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


def _clear_auth_state() -> None:
    st.session_state.auth_token = None
    st.session_state.auth_username = None
    st.session_state.auth_role = None


def main() -> None:
    """Run the Streamlit chat interface."""
    st.set_page_config(page_title="Enterprise Knowledge Assistant", layout="centered")
    st.title("Enterprise Knowledge Assistant")

    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "auth_token" not in st.session_state:
        _clear_auth_state()

    warm_up_backend(API_BASE_URL)

    backend_error: str | None = None
    me_info: dict[str, Any] | None = None
    try:
        me_info = fetch_auth_me(API_BASE_URL, st.session_state.auth_token)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 401 and st.session_state.auth_token:
            _clear_auth_state()
            st.sidebar.warning("Session expired or invalid. Please log in again.")
            try:
                me_info = fetch_auth_me(API_BASE_URL, None)
            except Exception as inner_exc:  # noqa: BLE001
                backend_error = f"Unable to connect to API at {API_BASE_URL}: {inner_exc}"
        else:
            backend_error = f"API error ({exc.response.status_code}): {exc.response.text}"
    except Exception as exc:  # noqa: BLE001
        backend_error = f"Unable to connect to API at {API_BASE_URL}: {exc}"

    with st.sidebar:
        st.header("Authentication")
        if backend_error:
            st.error(backend_error)
        elif me_info and me_info.get("authenticated"):
            st.success(f"Signed in as **{me_info['username']}**")
            st.markdown(f"**Current role:** `{me_info['role']}`")
            if st.button("Logout"):
                _clear_auth_state()
                st.rerun()
        else:
            guest_role = me_info["role"] if me_info else "guest"
            st.info("Guest (limited access)")
            st.markdown(f"**Current role:** `{guest_role}`")
            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Login")
            if submitted:
                if not username.strip() or not password:
                    st.error("Enter both username and password.")
                else:
                    try:
                        token_data = login_user(
                            base_url=API_BASE_URL,
                            username=username.strip(),
                            password=password,
                        )
                    except httpx.HTTPStatusError as exc:
                        if exc.response.status_code == 429:
                            retry_after = exc.response.headers.get("Retry-After")
                            suffix = f" Retry after {retry_after}s." if retry_after else ""
                            st.error(f"Too many failed login attempts.{suffix}")
                        elif exc.response.status_code == 401:
                            st.error("Invalid username or password.")
                        else:
                            st.error(f"Login failed ({exc.response.status_code}).")
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Login request failed: {exc}")
                    else:
                        st.session_state.auth_token = token_data["access_token"]
                        st.session_state.auth_username = token_data["username"]
                        st.session_state.auth_role = token_data["role"]
                        st.rerun()

        st.divider()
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
        disabled=bool(backend_error),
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
                    session_id=st.session_state.session_id,
                    history=history_payload,
                    auth_token=st.session_state.auth_token,
                )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 401 and st.session_state.auth_token:
                    _clear_auth_state()
                    st.error("Session expired. Please log in again.")
                elif exc.response.status_code == 429:
                    st.error("Too many requests. Please wait and try again.")
                else:
                    st.error(f"Request failed ({exc.response.status_code}).")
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
        render_assistant_message(assistant_msg)
        st.session_state.messages.append(assistant_msg)


if __name__ == "__main__":
    main()
