"""SQLite user storage with bcrypt password hashing."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import bcrypt

from src.config import DemoUserConfig

DUMMY_PASSWORD_HASH: str = bcrypt.hashpw(
    b"__constant_time_dummy_password__", bcrypt.gensalt()
).decode("utf-8")


@dataclass(frozen=True)
class UserRecord:
    """Stored user row in the authentication database."""

    username: str
    password_hash: str
    role: str


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    hashed = bcrypt.hashpw(plain_password.encode("utf-8"), bcrypt.gensalt())
    return hashed.decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    if not plain_password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"), password_hash.encode("utf-8")
        )
    except ValueError:
        return False


class UserStore:
    """SQLite-backed user store seeded from corpus.yaml demo_users."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ensure_schema()

    @property
    def db_path(self) -> Path:
        """Path to the SQLite user database."""
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def ensure_schema(self) -> None:
        """Create the users table if it does not already exist."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def seed_demo_users(self, demo_users: Sequence[DemoUserConfig]) -> int:
        """Seed or sync demo users from corpus.yaml using bcrypt password hashes."""
        seeded = 0
        with self._connect() as conn:
            for user in demo_users:
                row = conn.execute(
                    "SELECT password_hash, role FROM users WHERE username = ?",
                    (user.username,),
                ).fetchone()
                if (
                    row is not None
                    and row[1] == user.role
                    and verify_password(user.password, row[0])
                ):
                    continue
                pw_hash = hash_password(user.password)
                conn.execute(
                    """
                    INSERT INTO users (username, password_hash, role)
                    VALUES (?, ?, ?)
                    ON CONFLICT(username) DO UPDATE SET
                        password_hash = excluded.password_hash,
                        role = excluded.role
                    """,
                    (user.username, pw_hash, user.role),
                )
                seeded += 1
            conn.commit()
        return seeded

    def get_user(self, username: str) -> UserRecord | None:
        """Fetch a user record by username, or return None."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT username, password_hash, role FROM users WHERE username = ?",
                (username,),
            ).fetchone()
        if row is None:
            return None
        return UserRecord(username=str(row[0]), password_hash=str(row[1]), role=str(row[2]))

    def verify_credentials(self, username: str, password: str) -> UserRecord | None:
        """Verify username and password, running dummy bcrypt check if user is unknown."""
        user = self.get_user(username)
        target_hash = user.password_hash if user is not None else DUMMY_PASSWORD_HASH
        password_ok = verify_password(password, target_hash)
        if user is None or not password_ok:
            return None
        return user
