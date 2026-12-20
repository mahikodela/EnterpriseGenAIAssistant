"""Mocked-API tests for resetting chat state and /query history on identity changes."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import uuid

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from ui.shared import IDENTITY_CHANGE_NOTICE, reset_chat_for_identity_change

APP_PATH = Path(__file__).resolve().parent.parent / "ui" / "app.py"


class _FakeHttpxTransport:
    """In-memory mock for httpx.get / httpx.post used by the Streamlit UI."""

    def __init__(self) -> None:
        self.tokens: dict[str, dict[str, Any]] = {
            "tok-hr": {
                "authenticated": True,
                "username": "hr_demo",
                "role": "hr_admin",
                "can_view_dashboard": True,
            },
            "tok-emp": {
                "authenticated": True,
                "username": "employee_demo",
                "role": "employee",
                "can_view_dashboard": False,
            },
            "tok-emp2": {
                "authenticated": True,
                "username": "employee_other",
                "role": "employee",
                "can_view_dashboard": False,
            },
        }
        self.expired_tokens: set[str] = set()
        self.query_requests: list[dict[str, Any]] = []
        self._query_counter = 0

    def _response(
        self,
        method: str,
        url: str,
        status_code: int,
        payload: dict[str, Any],
    ) -> httpx.Response:
        req = httpx.Request(method, url)
        return httpx.Response(status_code=status_code, json=payload, request=req)

    def get(self, url: str, headers: dict[str, str] | None = None, **_: Any) -> httpx.Response:
        if url.endswith("/health"):
            return self._response("GET", url, 200, {"status": "ok"})
        if url.endswith("/auth/me"):
            auth_header = (headers or {}).get("Authorization", "")
            token = auth_header.removeprefix("Bearer ").strip() if auth_header else ""
            if token:
                if token in self.expired_tokens or token not in self.tokens:
                    return self._response("GET", url, 401, {"detail": "Token expired"})
                return self._response("GET", url, 200, self.tokens[token])
            return self._response(
                "GET",
                url,
                200,
                {
                    "authenticated": False,
                    "username": "guest",
                    "role": "employee",
                    "can_view_dashboard": False,
                },
            )
        if url.endswith("/metrics-summary"):
            return self._response("GET", url, 200, {"request_count": 0})
        raise AssertionError(f"Unexpected GET {url}")

    def post(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        json: dict[str, Any] | None = None,
        **_: Any,
    ) -> httpx.Response:
        body = json or {}
        if url.endswith("/auth/login"):
            username = str(body.get("username", ""))
            if username == "hr_demo":
                return self._response(
                    "POST",
                    url,
                    200,
                    {
                        "access_token": "tok-hr",
                        "username": "hr_demo",
                        "role": "hr_admin",
                    },
                )
            if username == "employee_demo":
                return self._response(
                    "POST",
                    url,
                    200,
                    {
                        "access_token": "tok-emp",
                        "username": "employee_demo",
                        "role": "employee",
                    },
                )
            return self._response("POST", url, 401, {"detail": "Invalid credentials"})

        if url.endswith("/query"):
            auth_header = (headers or {}).get("Authorization", "")
            token = auth_header.removeprefix("Bearer ").strip() if auth_header else ""
            if token and (token in self.expired_tokens or token not in self.tokens):
                return self._response("POST", url, 401, {"detail": "Token expired"})
            identity = self.tokens[token]["username"] if token else "guest"
            self._query_counter += 1
            self.query_requests.append(
                {
                    "identity": identity,
                    "question": body.get("question"),
                    "session_id": body.get("session_id"),
                    "history": list(body.get("history") or []),
                }
            )
            answer = (
                "Confidential HR severance matrix: 12 weeks."
                if identity == "hr_demo"
                else f"Public answer for {identity}."
            )
            return self._response(
                "POST",
                url,
                200,
                {
                    "answer": answer,
                    "citations": [],
                    "refused": False,
                    "refusal_reason": None,
                    "confidence": 0.9,
                    "trace_id": f"trace-{self._query_counter}",
                    "latency_ms": 12.0,
                },
            )

        raise AssertionError(f"Unexpected POST {url}")


@pytest.fixture
def fake_api(monkeypatch: pytest.MonkeyPatch) -> _FakeHttpxTransport:
    transport = _FakeHttpxTransport()
    monkeypatch.setattr(httpx, "get", transport.get)
    monkeypatch.setattr(httpx, "post", transport.post)
    return transport


def _all_info_texts(at: AppTest) -> list[str]:
    return [str(elem.value) for elem in at.info]


def test_reset_chat_for_identity_change_clears_all_chat_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ui.shared as shared_mod

    fake_state: dict[str, Any] = {
        "session_id": "old-session-id",
        "messages": [{"role": "assistant", "content": "Confidential HR salary band"}],
        "cached_answers": {"q1": "Confidential HR salary band"},
        "feedback_by_trace": {"trace-1": "up"},
        "rewrite_history": ["rewritten confidential query"],
        "history": [{"role": "user", "content": "salary band?"}],
    }

    class _FakeStreamlit:
        session_state = fake_state

    monkeypatch.setattr(shared_mod, "st", _FakeStreamlit())

    new_sid = reset_chat_for_identity_change()

    assert fake_state["messages"] == []
    assert fake_state["cached_answers"] == {}
    assert fake_state["feedback_by_trace"] == {}
    assert fake_state["rewrite_history"] == []
    assert "history" not in fake_state
    assert fake_state["session_id"] == new_sid
    assert new_sid != "old-session-id"
    assert str(uuid.UUID(new_sid)) == new_sid
    assert fake_state["identity_change_notice"] == IDENTITY_CHANGE_NOTICE


def test_logout_clears_messages_rotates_session_and_isolates_next_query_history(
    fake_api: _FakeHttpxTransport,
) -> None:
    at = AppTest.from_file(APP_PATH).run()
    assert not at.exception

    # Sign in as hr_demo
    at.sidebar.text_input[0].input("hr_demo")
    at.sidebar.text_input[1].input("pw")
    at.sidebar.button[0].click().run()
    assert not at.exception

    hr_session_id = at.session_state["session_id"]

    # Ask confidential HR question and populate chat state
    at.chat_input[0].set_value("What is the confidential severance policy?").run()
    assert not at.exception
    assert len(at.session_state["messages"]) == 2
    assert "Confidential HR severance matrix" in at.session_state["messages"][1]["content"]

    # Log out to guest
    logout_btn = next(b for b in at.sidebar.button if b.label == "Logout")
    logout_btn.click().run()
    assert not at.exception

    # Messages must be empty, session_id rotated, notice displayed
    assert at.session_state["messages"] == []
    assert at.session_state["cached_answers"] == {}
    assert at.session_state["feedback_by_trace"] == {}
    assert at.session_state["rewrite_history"] == []
    guest_session_id = at.session_state["session_id"]
    assert guest_session_id != hr_session_id
    assert IDENTITY_CHANGE_NOTICE in _all_info_texts(at)

    # Next /query as guest must carry zero history from hr_demo
    at.chat_input[0].set_value("What is the PTO policy?").run()
    assert not at.exception
    assert len(fake_api.query_requests) == 2
    guest_req = fake_api.query_requests[-1]
    assert guest_req["identity"] == "guest"
    assert guest_req["session_id"] == guest_session_id
    assert guest_req["history"] == []


def test_login_and_user_switch_clear_messages_rotate_session_and_isolate_history(
    fake_api: _FakeHttpxTransport,
) -> None:
    at = AppTest.from_file(APP_PATH).run()
    assert not at.exception

    # Guest sends a message first
    guest_session_id = at.session_state["session_id"]
    at.chat_input[0].set_value("Guest public question").run()
    assert len(at.session_state["messages"]) == 2

    # Login as hr_demo
    at.sidebar.text_input[0].input("hr_demo")
    at.sidebar.text_input[1].input("pw")
    at.sidebar.button[0].click().run()
    assert not at.exception

    assert at.session_state["messages"] == []
    hr_session_id = at.session_state["session_id"]
    assert hr_session_id != guest_session_id
    assert IDENTITY_CHANGE_NOTICE in _all_info_texts(at)

    # hr_demo receives confidential answer
    at.chat_input[0].set_value("Show confidential severance terms").run()
    assert len(at.session_state["messages"]) == 2
    assert fake_api.query_requests[-1]["history"] == []

    # Switch user directly via token change (hr_demo -> employee_demo)
    at.session_state["auth_token"] = "tok-emp"
    at.run()
    assert not at.exception

    assert at.session_state["messages"] == []
    emp_session_id = at.session_state["session_id"]
    assert emp_session_id != hr_session_id
    assert IDENTITY_CHANGE_NOTICE in _all_info_texts(at)

    # Next /query as employee_demo contains nothing from hr_demo
    at.chat_input[0].set_value("What holidays do we have?").run()
    assert not at.exception
    emp_req = fake_api.query_requests[-1]
    assert emp_req["identity"] == "employee_demo"
    assert emp_req["session_id"] == emp_session_id
    assert emp_req["history"] == []


def test_token_expiry_401_on_auth_me_resets_chat_and_clears_history(
    fake_api: _FakeHttpxTransport,
) -> None:
    at = AppTest.from_file(APP_PATH).run()
    assert not at.exception

    # Sign in as hr_demo and generate confidential message
    at.sidebar.text_input[0].input("hr_demo")
    at.sidebar.text_input[1].input("pw")
    at.sidebar.button[0].click().run()
    hr_session_id = at.session_state["session_id"]

    at.chat_input[0].set_value("Confidential HR compensation question").run()
    assert len(at.session_state["messages"]) == 2

    # Simulate token expiry -> /auth/me returns 401 and drops to guest
    fake_api.expired_tokens.add("tok-hr")
    at.run()
    assert not at.exception

    assert at.session_state["auth_token"] is None
    assert at.session_state["messages"] == []
    guest_session_id = at.session_state["session_id"]
    assert guest_session_id != hr_session_id
    assert IDENTITY_CHANGE_NOTICE in _all_info_texts(at)

    # Next /query must contain no prior HR history
    at.chat_input[0].set_value("Follow up after expiry").run()
    assert not at.exception
    guest_req = fake_api.query_requests[-1]
    assert guest_req["identity"] == "guest"
    assert guest_req["session_id"] == guest_session_id
    assert guest_req["history"] == []


def test_same_role_user_switch_and_mid_query_401_reset_chat(
    fake_api: _FakeHttpxTransport,
) -> None:
    at = AppTest.from_file(APP_PATH).run()
    assert not at.exception

    # Start as employee_demo and ask a question
    at.sidebar.text_input[0].input("employee_demo")
    at.sidebar.text_input[1].input("pw")
    at.sidebar.button[0].click().run()
    emp1_sid = at.session_state["session_id"]

    at.chat_input[0].set_value("Employee 1 question").run()
    assert len(at.session_state["messages"]) == 2

    # Switch to another username with the exact same role ("employee")
    at.session_state["auth_token"] = "tok-emp2"
    at.run()
    assert not at.exception
    assert at.session_state["messages"] == []
    emp2_sid = at.session_state["session_id"]
    assert emp2_sid != emp1_sid
    assert IDENTITY_CHANGE_NOTICE in _all_info_texts(at)

    # Next /query has empty history; then expire token right before /query
    at.chat_input[0].set_value("Employee 2 first question").run()
    assert fake_api.query_requests[-1]["history"] == []

    fake_api.expired_tokens.add("tok-emp2")
    # Simulate stale page where /auth/me hadn't re-checked yet, or call /query directly after expiry:
    # Even simpler: check that mid-query 401 wipes messages and rotates session_id.
    at2 = AppTest.from_file(APP_PATH).run()
    at2.sidebar.text_input[0].input("hr_demo")
    at2.sidebar.text_input[1].input("pw")
    at2.sidebar.button[0].click().run()
    at2.chat_input[0].set_value("Confidential HR query").run()
    sid_before_mid_401 = at2.session_state["session_id"]

    orig_get = fake_api.get

    def _stale_me_get(url: str, headers: dict[str, str] | None = None, **kw: Any) -> httpx.Response:
        if url.endswith("/auth/me") and (headers or {}).get("Authorization") == "Bearer tok-hr":
            return fake_api._response("GET", url, 200, fake_api.tokens["tok-hr"])
        return orig_get(url, headers=headers, **kw)

    fake_api.expired_tokens.add("tok-hr")
    fake_api_get_orig = httpx.get
    try:
        httpx.get = _stale_me_get  # type: ignore[assignment]
        at2.chat_input[0].set_value("Should hit 401 on /query").run()
    finally:
        httpx.get = fake_api_get_orig  # type: ignore[assignment]

    assert not at2.exception
    assert at2.session_state["auth_token"] is None
    assert at2.session_state["messages"] == []
    assert at2.session_state["session_id"] != sid_before_mid_401
    assert IDENTITY_CHANGE_NOTICE in _all_info_texts(at2)

