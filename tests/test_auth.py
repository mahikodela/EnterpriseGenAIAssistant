"""Unit and API tests for authentication, JWT validation, rate limiting, and RBAC."""

from __future__ import annotations

import base64
import json
import logging
import sqlite3
import time
from pathlib import Path

import bcrypt
import jwt
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api.main import build_pipeline, create_app
from src.auth.deps import AuthContext
from src.auth.ratelimit import LoginRateLimiter
from src.auth.store import UserStore
from src.auth.tokens import JWT_ALGORITHM, create_access_token
from src.config import (
    CorpusConfig,
    DemoUserConfig,
    RawPathsConfig,
    clear_config_cache,
    load_corpus_config,
)
from src.schemas import AnswerResponse, Chunk
from src.store.vectorstore import VectorStore

TEST_ONLY_SECRET: str = "test-only-auth-secret-at-least-32-bytes-long"


class _TopicEmbedder:
    """Deterministic embedder separating public, internal, and confidential topics."""

    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for s in sentences:
            low = s.lower()
            v = [
                1.0 + 4.0 * float("onboarding" in low or "buddy" in low),
                1.0 + 4.0 * float("code review" in low or "deploy" in low),
                1.0 + 4.0 * float("password" in low or "mfa" in low),
            ]
            norm = sum(x * x for x in v) ** 0.5
            vectors.append([x / norm for x in v])
        return vectors


class _GroundedMockLLM:
    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        response_mime_type: str | None = None,
        use_cache: bool = True,
    ) -> str:
        ctx_start = prompt.find("<context_data>")
        ctx_end = prompt.find("</context_data>")
        context = prompt[ctx_start:ctx_end].lower() if ctx_start != -1 else ""
        if "mfa" in context or "password" in context:
            return json.dumps(
                {
                    "answer": "MFA is required and minimum password length is 12 characters [1].",
                    "cited": [1],
                    "can_answer": True,
                }
            )
        if "code review" in context:
            return json.dumps(
                {
                    "answer": "Code review requires maintainer approval [1].",
                    "cited": [1],
                    "can_answer": True,
                }
            )
        if "buddy" in context or "onboarding" in context:
            return json.dumps(
                {
                    "answer": "Onboarding buddies help new hires during week one [1].",
                    "cited": [1],
                    "can_answer": True,
                }
            )
        return json.dumps({"answer": "Insufficient context.", "cited": [], "can_answer": False})


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _make_alg_none_token(username: str, role: str, exp: int) -> str:
    header = _b64url(json.dumps({"alg": "none", "typ": "JWT"}).encode("utf-8"))
    payload = _b64url(
        json.dumps({"sub": username, "role": role, "exp": exp}).encode("utf-8")
    )
    return f"{header}.{payload}."


def _make_auth_test_app(
    tmp_path: Path,
    *,
    secret: str = TEST_ONLY_SECRET,
    now_clock: list[float] | None = None,
) -> tuple[TestClient, CorpusConfig, Path, AuthContext]:
    cfg = CorpusConfig(
        corpus_name="auth_test",
        raw_paths=RawPathsConfig(unstructured=["data/raw/unstructured/pub"], structured=[]),
        folder_to_access_level={"data/raw/unstructured/pub": "public"},
        roles={
            "employee": ["public", "internal"],
            "manager": ["public", "internal"],
            "hr_admin": ["public", "internal", "confidential"],
        },
        demo_users=[
            DemoUserConfig(username="employee_demo", password="Employee@123", role="employee"),
            DemoUserConfig(username="manager_demo", password="Manager@123", role="manager"),
            DemoUserConfig(username="hr_demo", password="HrAdmin@123", role="hr_admin"),
        ],
        structured_sources=[],
        refusal_score_threshold=0.5,
        chunk_size=384,
        chunk_overlap=48,
    )
    store = VectorStore(
        persist_dir=tmp_path / "chroma",
        collection_name="auth_test_chunks",
        embedder=_TopicEmbedder(),
        query_instruction="",
    )
    store.upsert(
        [
            Chunk(
                id="pub-1",
                text="Onboarding > Buddies\n\nOnboarding buddies help new hires during week one.",
                source="data/raw/unstructured/onboarding/buddies.md",
                page=None,
                section="Buddies",
                doc_type="md",
                access_level="public",
                content_hash="hp1",
                metadata={"title": "Onboarding"},
            ),
            Chunk(
                id="int-1",
                text="Engineering > Code Review\n\nCode review requires maintainer approval.",
                source="data/raw/unstructured/engineering/code_review.md",
                page=None,
                section="Code Review",
                doc_type="md",
                access_level="internal",
                content_hash="hi1",
                metadata={"title": "Engineering"},
            ),
            Chunk(
                id="conf-1",
                text="Security > Password Standard\n\nPassword minimum length is 12 characters and MFA is required.",
                source="data/raw/unstructured/security/password.md",
                page=None,
                section="Password Standard",
                doc_type="md",
                access_level="confidential",
                content_hash="hc1",
                metadata={"title": "Security"},
            ),
        ]
    )

    db_path = tmp_path / "auth.db"
    user_store = UserStore(db_path)
    user_store.seed_demo_users(cfg.demo_users)
    limiter = LoginRateLimiter(
        now_fn=(lambda: now_clock[0]) if now_clock is not None else time.time
    )
    auth_ctx = AuthContext(
        user_store=user_store,
        corpus_config=cfg,
        auth_secret=secret,
        rate_limiter=limiter,
    )
    pipeline = build_pipeline(
        corpus_config=cfg,
        vector_store=store,
        llm=_GroundedMockLLM(),
        auth_context=auth_ctx,
    )
    return TestClient(create_app(pipeline)), cfg, db_path, auth_ctx


def test_lowest_privilege_role_tie_break_and_demo_users_validation() -> None:
    repo_cfg = load_corpus_config()
    assert len(repo_cfg.demo_users) == 3
    assert repo_cfg.lowest_privilege_role() == "employee"

    # Tie-break on equal access-level sets selects alphabetically first role name ("alpha")
    tied = CorpusConfig(
        corpus_name="tie_roles",
        raw_paths=RawPathsConfig(unstructured=[], structured=[]),
        folder_to_access_level={},
        roles={
            "zeta": ["public", "internal"],
            "alpha": ["public", "internal"],
            "admin": ["public", "internal", "confidential"],
        },
        demo_users=[DemoUserConfig(username="a1", password="pw1", role="alpha")],
        structured_sources=[],
        refusal_score_threshold=0.5,
        chunk_size=384,
        chunk_overlap=48,
    )
    assert tied.lowest_privilege_role() == "alpha"

    with pytest.raises(ValidationError):
        CorpusConfig(
            corpus_name="bad_demo",
            raw_paths=RawPathsConfig(unstructured=[], structured=[]),
            folder_to_access_level={},
            roles={"employee": ["public", "internal"]},
            demo_users=[
                DemoUserConfig(username="bad", password="pw", role="nonexistent_role")
            ],
            structured_sources=[],
            refusal_score_threshold=0.5,
            chunk_size=384,
            chunk_overlap=48,
        )


def test_startup_fails_without_or_short_auth_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AUTH_SECRET", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEN_MODEL", "test-gen")
    monkeypatch.setenv("JUDGE_MODEL", "test-judge")
    monkeypatch.setenv("EMBED_MODEL", "test-embed")
    monkeypatch.setenv("RERANK_MODEL", "test-rerank")
    monkeypatch.setenv("PROMPT_CANARY", "test-canary-secret-value")
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))

    # Point DEFAULT_ENV_PATH away from real .env
    import src.config as cfg_mod

    monkeypatch.setattr(cfg_mod, "DEFAULT_ENV_PATH", tmp_path / ".missing.env")
    clear_config_cache()

    with pytest.raises((RuntimeError, ValidationError)):
        build_pipeline()

    monkeypatch.setenv("AUTH_SECRET", "short-secret")
    clear_config_cache()
    with pytest.raises((RuntimeError, ValidationError)):
        build_pipeline()


def test_passwords_in_sqlite_are_bcrypt_hashed_and_reseeded_on_change(
    tmp_path: Path,
) -> None:
    _, cfg, db_path, _ = _make_auth_test_app(tmp_path)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT username, password_hash, role FROM users").fetchall()
    assert len(rows) == 3
    pw_map = {u.username: u.password for u in cfg.demo_users}
    for username, stored_hash, _ in rows:
        plain = pw_map[username]
        assert stored_hash != plain
        assert stored_hash.startswith("$2")
        assert bcrypt.checkpw(plain.encode("utf-8"), stored_hash.encode("utf-8"))

    # Re-seeding with updated password updates the hash
    store = UserStore(db_path)
    store.seed_demo_users(
        [DemoUserConfig(username="employee_demo", password="NewPassword@456", role="employee")]
    )
    updated = store.get_user("employee_demo")
    assert updated is not None
    assert bcrypt.checkpw(b"NewPassword@456", updated.password_hash.encode("utf-8"))


def test_login_rate_limit_case_insensitive_me_and_token_rejection(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    clock = [time.time()]
    client, _, db_path, auth_ctx = _make_auth_test_app(
        tmp_path, secret=TEST_ONLY_SECRET, now_clock=clock
    )

    # Correct login works and /auth/me returns user identity
    ok = client.post(
        "/auth/login",
        json={"username": "hr_demo", "password": "HrAdmin@123"},
    )
    assert ok.status_code == 200
    token_body = ok.json()
    assert token_body["token_type"] == "bearer"
    assert token_body["expires_in"] == 3600
    assert token_body["role"] == "hr_admin"

    me = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {token_body['access_token']}"},
    )
    assert me.status_code == 200
    assert me.json() == {
        "username": "hr_demo",
        "role": "hr_admin",
        "authenticated": True,
        "can_view_dashboard": False,
    }

    # No token -> /auth/me returns guest info
    guest_me = client.get("/auth/me")
    assert guest_me.status_code == 200
    assert guest_me.json() == {
        "username": "guest",
        "role": "employee",
        "authenticated": False,
        "can_view_dashboard": False,
    }

    # Wrong password and unknown user return IDENTICAL generic 401 response
    bad_unknown = client.post(
        "/auth/login",
        json={"username": "nobody", "password": "WrongPasswordSecret!"},
    )
    assert bad_unknown.status_code == 401

    with caplog.at_level(logging.WARNING):
        for idx in range(5):
            # Mix case across attempts: "Employee_Demo" and "employee_demo" share counter
            uname = "Employee_Demo" if idx % 2 == 0 else "employee_demo"
            bad_pw = client.post(
                "/auth/login",
                json={"username": uname, "password": "WrongPasswordSecret!"},
            )
            assert bad_pw.status_code == 401
            assert bad_pw.json() == bad_unknown.json()

        # 6th attempt triggers 429 with Retry-After header
        locked = client.post(
            "/auth/login",
            json={"username": "employee_demo", "password": "Employee@123"},
        )
        assert locked.status_code == 429
        assert int(locked.headers["Retry-After"]) >= 1

    # No secret, token, or password leaked in logs
    assert "WrongPasswordSecret!" not in caplog.text
    assert TEST_ONLY_SECRET not in caplog.text
    assert token_body["access_token"] not in caplog.text

    # Advance past 5-minute window and log in -> succeeds and resets counter
    clock[0] += 301.0
    unlocked = client.post(
        "/auth/login",
        json={"username": "employee_demo", "password": "Employee@123"},
    )
    assert unlocked.status_code == 200

    # Expired token -> 401
    expired_token = create_access_token(
        "hr_demo", "hr_admin", secret=TEST_ONLY_SECRET, expires_seconds=-10
    )
    for route, method in (("/auth/me", "GET"), ("/query", "POST")):
        res = (
            client.get(route, headers={"Authorization": f"Bearer {expired_token}"})
            if method == "GET"
            else client.post(
                route,
                headers={"Authorization": f"Bearer {expired_token}"},
                json={"question": "What are password standards?"},
            )
        )
        assert res.status_code == 401

    # Tampered token -> 401
    parts = token_body["access_token"].split(".")
    tampered = f"{parts[0]}.{parts[1]}.tamperedsig"
    assert (
        client.get("/auth/me", headers={"Authorization": f"Bearer {tampered}"}).status_code
        == 401
    )
    assert (
        client.post(
            "/query",
            headers={"Authorization": f"Bearer {tampered}"},
            json={"question": "What are password standards?"},
        ).status_code
        == 401
    )

    # Token signed with another secret -> 401
    other_secret_token = jwt.encode(
        {"sub": "hr_demo", "role": "hr_admin", "iat": int(clock[0]), "exp": int(clock[0]) + 3600},
        "completely-different-secret-32-bytes-long",
        algorithm=JWT_ALGORITHM,
    )
    assert (
        client.get(
            "/auth/me", headers={"Authorization": f"Bearer {other_secret_token}"}
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/query",
            headers={"Authorization": f"Bearer {other_secret_token}"},
            json={"question": "What are password standards?"},
        ).status_code
        == 401
    )

    # alg=none token -> 401
    alg_none = _make_alg_none_token("hr_demo", "hr_admin", int(clock[0]) + 3600)
    assert (
        client.get("/auth/me", headers={"Authorization": f"Bearer {alg_none}"}).status_code
        == 401
    )
    assert (
        client.post(
            "/query",
            headers={"Authorization": f"Bearer {alg_none}"},
            json={"question": "What are password standards?"},
        ).status_code
        == 401
    )

    # DB role is used over JWT claim, and deleted user -> 401
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE users SET role = 'employee' WHERE username = 'hr_demo'")
        conn.commit()
    me_downgraded = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {token_body['access_token']}"},
    )
    assert me_downgraded.status_code == 200
    assert me_downgraded.json()["role"] == "employee"

    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM users WHERE username = 'hr_demo'")
        conn.commit()
    assert (
        client.get(
            "/auth/me",
            headers={"Authorization": f"Bearer {token_body['access_token']}"},
        ).status_code
        == 401
    )


def test_rbac_guest_forged_body_role_ignored_and_demo_role_levels(
    tmp_path: Path,
) -> None:
    client, _, _, _ = _make_auth_test_app(tmp_path)

    # No token -> guest role, no confidential citations
    guest_resp = AnswerResponse.model_validate(
        client.post(
            "/query",
            json={"question": "What are the password standards and MFA requirements?"},
        ).json()
    )
    assert guest_resp.refused is True
    assert all("password.md" not in c.source for c in guest_resp.citations)

    # Body containing role=hr_admin with no token has NO effect
    forged_body_resp = AnswerResponse.model_validate(
        client.post(
            "/query",
            json={
                "question": "What are the password standards and MFA requirements?",
                "role": "hr_admin",
            },
        ).json()
    )
    assert forged_body_resp.refused is True
    assert all("password.md" not in c.source for c in forged_body_resp.citations)

    # Each demo role gets exactly its allowed access levels
    tokens: dict[str, str] = {}
    for uname, pw in (
        ("employee_demo", "Employee@123"),
        ("manager_demo", "Manager@123"),
        ("hr_demo", "HrAdmin@123"),
    ):
        res = client.post("/auth/login", json={"username": uname, "password": pw})
        assert res.status_code == 200
        tokens[uname] = res.json()["access_token"]

    for uname in ("employee_demo", "manager_demo"):
        pub_ans = AnswerResponse.model_validate(
            client.post(
                "/query",
                headers={"Authorization": f"Bearer {tokens[uname]}"},
                json={"question": "How do onboarding buddies help?"},
            ).json()
        )
        assert pub_ans.refused is False
        assert any("buddies.md" in c.source for c in pub_ans.citations)

        int_ans = AnswerResponse.model_validate(
            client.post(
                "/query",
                headers={"Authorization": f"Bearer {tokens[uname]}"},
                json={"question": "How does code review work?"},
            ).json()
        )
        assert int_ans.refused is False
        assert any("code_review.md" in c.source for c in int_ans.citations)

        conf_ans = AnswerResponse.model_validate(
            client.post(
                "/query",
                headers={"Authorization": f"Bearer {tokens[uname]}"},
                json={"question": "What are the password standards and MFA requirements?"},
            ).json()
        )
        assert conf_ans.refused is True
        assert all("password.md" not in c.source for c in conf_ans.citations)

    hr_ans = AnswerResponse.model_validate(
        client.post(
            "/query",
            headers={"Authorization": f"Bearer {tokens['hr_demo']}"},
            json={"question": "What are the password standards and MFA requirements?"},
        ).json()
    )
    assert hr_ans.refused is False
    assert any("password.md" in c.source for c in hr_ans.citations)
