"""HS256 JWT creation and verification."""

from __future__ import annotations

import time

import jwt

JWT_ALGORITHM: str = "HS256"
TOKEN_EXPIRY_MINUTES: int = 60
TOKEN_EXPIRY_SECONDS: int = TOKEN_EXPIRY_MINUTES * 60
MIN_AUTH_SECRET_LENGTH: int = 32


class TokenError(Exception):
    """Raised when a JWT is invalid, expired, tampered, or uses an invalid algorithm."""


def validate_auth_secret(secret: str | None) -> str:
    """Validate that AUTH_SECRET is present and at least 32 characters long."""
    cleaned = (secret or "").strip()
    if len(cleaned) < MIN_AUTH_SECRET_LENGTH:
        raise RuntimeError(
            f"AUTH_SECRET must be set and at least {MIN_AUTH_SECRET_LENGTH} characters long."
        )
    return cleaned


def create_access_token(
    username: str,
    role: str,
    *,
    secret: str,
    expires_seconds: int = TOKEN_EXPIRY_SECONDS,
    now: float | None = None,
) -> str:
    """Create a signed HS256 JWT with sub, role, iat, and exp claims."""
    valid_secret = validate_auth_secret(secret)
    issued_at = int(now if now is not None else time.time())
    payload = {
        "sub": username,
        "role": role,
        "iat": issued_at,
        "exp": issued_at + expires_seconds,
    }
    return str(jwt.encode(payload, valid_secret, algorithm=JWT_ALGORITHM))


def verify_access_token(token: str, *, secret: str) -> tuple[str, str]:
    """Verify an HS256 JWT and return (username, role), rejecting alg=none/expired/tampered."""
    valid_secret = validate_auth_secret(secret)
    try:
        header = jwt.get_unverified_header(token)
        if header.get("alg") != JWT_ALGORITHM:
            raise TokenError("Unsupported token signing algorithm")
        payload = jwt.decode(
            token,
            valid_secret,
            algorithms=[JWT_ALGORITHM],
            options={"require": ["sub", "role", "exp"]},
        )
    except TokenError:
        raise
    except jwt.PyJWTError as exc:
        raise TokenError("Invalid or expired authentication token") from exc

    sub = payload.get("sub")
    role = payload.get("role")
    if not isinstance(sub, str) or not sub.strip() or not isinstance(role, str) or not role.strip():
        raise TokenError("Invalid authentication token claims")
    return sub, role
