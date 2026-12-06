"""Authentication: bcrypt password hashes + JWT sessions.

Design (matches the architecture deck's "JWT for the tenant user session"):
  * login(username, password)  -> access token (short, stateless) + refresh token (long, revocable)
  * the TENANT and the USER are taken from the token claims, never from the request
    body/URL -- a client cannot ask for another tenant's data;
  * access token claims: sub=user_id, tid=tenant_id, role, typ=access, exp, iat, jti
  * refresh tokens carry a jti stored in Postgres (refresh_tokens); logout revokes it, and a
    refresh rotates it (old jti revoked, new one issued), so a stolen refresh token is
    single-use.
"""
from __future__ import annotations

import os
import secrets
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

import bcrypt
import jwt

ACCESS_TTL = int(os.environ.get("STI_ACCESS_TTL", 30 * 60))          # 30 min
REFRESH_TTL = int(os.environ.get("STI_REFRESH_TTL", 7 * 24 * 3600))  # 7 days
ALGO = "HS256"


class AuthError(Exception):
    def __init__(self, message: str, status: int = 401):
        super().__init__(message)
        self.message, self.status = message, status


def hash_password(pw: str) -> str:
    return bcrypt.hashpw(pw.encode()[:72], bcrypt.gensalt(rounds=10)).decode()


def verify_password(pw: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(pw.encode()[:72], hashed.encode())
    except ValueError:
        return False


def jwt_secret() -> str:
    s = os.environ.get("STI_JWT_SECRET")
    if not s:
        # dev fallback: an ephemeral secret (tokens die on restart). Production sets STI_JWT_SECRET.
        global _EPHEMERAL
        try:
            _EPHEMERAL
        except NameError:
            _EPHEMERAL = secrets.token_hex(32)
        s = _EPHEMERAL
    return s


@dataclass
class Principal:
    user_id: str
    tenant_id: str
    role: str
    username: str = ""

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


def _encode(claims: dict) -> str:
    return jwt.encode(claims, jwt_secret(), algorithm=ALGO)


def issue_tokens(store, user: dict) -> dict:
    now = int(time.time())
    base = {"sub": user["user_id"], "tid": user["tenant_id"], "role": user["role"], "usr": user["username"], "iat": now}
    access = _encode({**base, "typ": "access", "exp": now + ACCESS_TTL, "jti": uuid.uuid4().hex})
    r_jti = uuid.uuid4().hex
    refresh = _encode({**base, "typ": "refresh", "exp": now + REFRESH_TTL, "jti": r_jti})
    store.save_refresh(r_jti, user["user_id"], datetime.fromtimestamp(now + REFRESH_TTL, tz=timezone.utc))
    return {"access_token": access, "refresh_token": refresh, "token_type": "bearer", "expires_in": ACCESS_TTL}


def decode(token: str, expected_type: str) -> dict:
    try:
        claims = jwt.decode(token, jwt_secret(), algorithms=[ALGO], options={"require": ["exp", "sub", "tid", "typ"]})
    except jwt.ExpiredSignatureError:
        raise AuthError("Session expired - please sign in again") from None
    except jwt.PyJWTError:
        raise AuthError("Invalid token") from None
    if claims.get("typ") != expected_type:
        raise AuthError("Wrong token type")
    return claims


def principal_from_access(token: str) -> Principal:
    c = decode(token, "access")
    return Principal(user_id=c["sub"], tenant_id=c["tid"], role=c.get("role", "member"), username=c.get("usr", ""))


def login(store, tenant_id: str, username: str, password: str) -> tuple[dict, dict]:
    user = store.get_user_by_username(tenant_id, username)
    # constant-ish time: always run bcrypt even for unknown users
    ok = verify_password(password, user["password_hash"] if user else "$2b$10$" + "x" * 53)
    if not user or not ok:
        raise AuthError("Incorrect username or password")
    return user, issue_tokens(store, user)


def refresh(store, refresh_token: str) -> tuple[dict, dict]:
    c = decode(refresh_token, "refresh")
    if not store.refresh_valid(c["jti"]):
        raise AuthError("Refresh token revoked or expired")
    user = store.get_user(c["sub"])
    if user is None:
        raise AuthError("User no longer exists")
    store.revoke_refresh(c["jti"])               # rotation: single use
    return user, issue_tokens(store, user)


def logout(store, refresh_token: str) -> None:
    try:
        c = decode(refresh_token, "refresh")
    except AuthError:
        return
    store.revoke_refresh(c["jti"])
