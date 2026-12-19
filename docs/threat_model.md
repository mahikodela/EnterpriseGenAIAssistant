# Threat Model

## Authentication and authorization

| Threat | Attack Vector | Mitigation & Control |
| --- | --- | --- |
| **Privilege escalation via forged request body** | Attacker sends `{"question": "...", "role": "hr_admin"}` to `POST /query` without credentials or with a lower-privilege token. | `QueryPayload` in `src/schemas.py` omits `role` and uses `ConfigDict(extra="ignore")`. `POST /query` derives the retrieval role exclusively from `Depends(get_current_role)` (`src/auth/deps.py`), which resolves guest access (`lowest_privilege_role()`) or the authenticated user's DB role. |
| **Token forgery and tampering** | Attacker modifies JWT claims (e.g., `sub` or `role`) or signs a token with an arbitrary key. | `src/auth/tokens.py` enforces `HS256` signature verification against `AUTH_SECRET` (`>= 32` chars, validated at API startup), requires `exp`, `sub`, and `role`, and `src/auth/deps.py` re-queries SQLite `users` on every request so deleted/downgraded users cannot reuse stale claims. |
| **`alg=none` signature bypass** | Attacker crafts an unsigned JWT with header `{"alg": "none"}`. | `verify_access_token` explicitly checks `jwt.get_unverified_header(token).get("alg") == "HS256"` and calls `jwt.decode(..., algorithms=["HS256"])`, rejecting `alg=none` with HTTP `401`. |
| **Credential brute force** | Attacker scripts repeated password guesses against `POST /auth/login`. | `LoginRateLimiter` (`src/auth/ratelimit.py`) enforces a per-process sliding window of 5 failed attempts per lowercased username per 5 minutes, returning HTTP `429` with a `Retry-After` header and resetting on successful login. |
| **User enumeration** | Attacker probes `POST /auth/login` to distinguish existing vs. non-existent usernames by error text or response timing. | Unknown usernames and wrong passwords return the identical generic `401` message (`"Invalid username or password"`). `UserStore.verify_credentials` runs `bcrypt.checkpw` against `DUMMY_PASSWORD_HASH` when a username does not exist. |
| **Secret, token, and password leakage** | Secrets or credentials exposed via source code, SQLite DB, logs, or API startup defaults. | `AUTH_SECRET` has no default and API startup fails if missing or `< 32` chars; `users` table stores only `bcrypt` hashes; logs and errors omit passwords, tokens, and secrets; CORS is restricted to `UI_ORIGIN`. |
