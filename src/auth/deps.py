"""FastAPI authentication dependencies resolving user identity and DB-backed role."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Header, HTTPException, Request

from src.auth.ratelimit import LoginRateLimiter
from src.auth.store import UserStore
from src.auth.tokens import TokenError, validate_auth_secret, verify_access_token
from src.config import CorpusConfig
from src.schemas import UserInfo


@dataclass
class AuthContext:
    """Shared authentication state bound to a FastAPI application pipeline."""

    user_store: UserStore
    corpus_config: CorpusConfig
    auth_secret: str
    rate_limiter: LoginRateLimiter

    def __post_init__(self) -> None:
        self.auth_secret = validate_auth_secret(self.auth_secret)

    def resolve_user(self, authorization: str | None) -> UserInfo:
        """Resolve UserInfo from optional Bearer token, looking up DB role for tokens."""
        dashboard_roles = set(self.corpus_config.dashboard_roles)
        if authorization is None or not authorization.strip():
            guest_role = self.corpus_config.lowest_privilege_role()
            return UserInfo(
                username="guest",
                role=guest_role,
                authenticated=False,
                can_view_dashboard=guest_role in dashboard_roles,
            )

        parts = authorization.strip().split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
            raise HTTPException(status_code=401, detail="Invalid authentication credentials")

        token = parts[1].strip()
        try:
            username, _ = verify_access_token(token, secret=self.auth_secret)
        except TokenError as exc:
            raise HTTPException(
                status_code=401, detail="Invalid or expired authentication token"
            ) from exc

        user_record = self.user_store.get_user(username)
        if user_record is None or user_record.role not in self.corpus_config.roles:
            raise HTTPException(
                status_code=401, detail="Invalid or expired authentication token"
            )

        return UserInfo(
            username=user_record.username,
            role=user_record.role,
            authenticated=True,
            can_view_dashboard=user_record.role in dashboard_roles,
        )


def _extract_auth_context(request: Request) -> AuthContext:
    getter = getattr(request.app.state, "get_pipeline", None)
    if getter is None:
        raise RuntimeError("Application auth pipeline is not configured.")
    pipeline = getter()
    return pipeline.auth_context  # type: ignore[no-any-return]


def get_current_user_info(
    request: Request,
    authorization: str | None = Header(default=None),
) -> UserInfo:
    """FastAPI dependency returning authenticated UserInfo or guest UserInfo."""
    auth_ctx = _extract_auth_context(request)
    return auth_ctx.resolve_user(authorization)


def get_current_role(
    request: Request,
    authorization: str | None = Header(default=None),
) -> str:
    """FastAPI dependency returning the server-resolved role for retrieval."""
    return get_current_user_info(request, authorization).role
