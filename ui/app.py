"""Streamlit multipage entrypoint for Chat and authorized Operations Dashboard."""

from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Any
import uuid

import httpx
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ui.shared import (
    API_BASE_URL,
    IDENTITY_CHANGE_NOTICE,
    clear_auth_state,
    fetch_auth_me,
    inject_cream_theme,
    login_user,
    reset_chat_for_identity_change,
    warm_up_backend,
)
from ui.views.chat import render_chat_page
from ui.views.dashboard import render_dashboard_page


def _identity_tuple(me_info: dict[str, Any] | None) -> tuple[str, str] | None:
    if not me_info:
        return None
    username = str(me_info.get("username") or "").strip()
    role = str(me_info.get("role") or "").strip()
    if not username and not role:
        return None
    return (username, role)


def _sync_identity_state(me_info: dict[str, Any] | None) -> bool:
    """Compare previous (username, role) in session_state with me_info; reset chat on change."""
    new_identity = _identity_tuple(me_info)
    if new_identity is None:
        return False
    prev_identity = st.session_state.get("active_identity")
    if prev_identity is None:
        prev_username = st.session_state.get("auth_username")
        prev_role = st.session_state.get("auth_role")
        if prev_username is not None or prev_role is not None:
            prev_identity = (str(prev_username or "").strip(), str(prev_role or "").strip())

    if prev_identity is not None and prev_identity != new_identity:
        reset_chat_for_identity_change()
        st.session_state["active_identity"] = new_identity
        return True

    st.session_state["active_identity"] = new_identity
    return False


def _render_sidebar_auth(
    me_info: dict[str, Any] | None, backend_error: str | None
) -> None:
    with st.sidebar:
        st.header("Account")
        if backend_error:
            st.error(backend_error)
            return

        if me_info and me_info.get("authenticated"):
            username = html.escape(str(me_info["username"]))
            role = html.escape(str(me_info["role"]))
            st.markdown(f"Signed in as **{username}**")
            st.markdown(
                f'<div class="role-badge">Role: {role}</div>',
                unsafe_allow_html=True,
            )
            if st.button("Logout"):
                clear_auth_state()
                reset_chat_for_identity_change()
                st.session_state["active_identity"] = None
                st.session_state["identity_change_notice"] = IDENTITY_CHANGE_NOTICE
                st.rerun()
        else:
            guest_role = html.escape(str(me_info["role"])) if me_info else "guest"
            st.markdown("Guest access")
            st.markdown(
                f'<div class="role-badge">Role: {guest_role} (limited)</div>',
                unsafe_allow_html=True,
            )
            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign in")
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
                            st.error(f"Too many login attempts.{suffix}")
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
                        reset_chat_for_identity_change()
                        st.session_state["active_identity"] = (
                            str(token_data.get("username") or "").strip(),
                            str(token_data.get("role") or "").strip(),
                        )
                        st.session_state["identity_change_notice"] = IDENTITY_CHANGE_NOTICE
                        st.rerun()
        st.divider()


def main() -> None:
    """Configure page theme, resolve identity, and mount multipage navigation."""
    st.set_page_config(page_title="Knowledge Assistant", layout="centered")
    inject_cream_theme()

    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "cached_answers" not in st.session_state:
        st.session_state.cached_answers = {}
    if "feedback_by_trace" not in st.session_state:
        st.session_state.feedback_by_trace = {}
    if "rewrite_history" not in st.session_state:
        st.session_state.rewrite_history = []
    if "auth_token" not in st.session_state:
        clear_auth_state()

    warm_up_backend(API_BASE_URL)

    backend_error: str | None = None
    me_info: dict[str, Any] | None = None
    try:
        me_info = fetch_auth_me(API_BASE_URL, st.session_state.auth_token)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 401 and st.session_state.auth_token:
            clear_auth_state()
            st.sidebar.warning("Session expired. Please sign in again.")
            try:
                me_info = fetch_auth_me(API_BASE_URL, None)
            except Exception as inner_exc:  # noqa: BLE001
                reset_chat_for_identity_change()
                st.session_state["active_identity"] = None
                backend_error = f"Unable to connect to API at {API_BASE_URL}: {inner_exc}"
        else:
            backend_error = f"API error ({exc.response.status_code}): {exc.response.text}"
    except Exception as exc:  # noqa: BLE001
        backend_error = f"Unable to connect to API at {API_BASE_URL}: {exc}"

    if me_info is not None:
        _sync_identity_state(me_info)

    st.session_state.backend_error = backend_error
    can_view_dashboard = bool(me_info and me_info.get("can_view_dashboard"))
    st.session_state.can_view_dashboard = can_view_dashboard

    _render_sidebar_auth(me_info, backend_error)

    pages = [
        st.Page(render_chat_page, title="Chat", default=True),
    ]
    if can_view_dashboard:
        pages.append(st.Page(render_dashboard_page, title="Dashboard"))

    navigation = st.navigation(pages)
    navigation.run()


if __name__ == "__main__":
    main()
