import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sti import auth


class FakeStore:
    def __init__(self):
        self.users = {"alice": {"user_id": "u-alice", "tenant_id": "t1", "username": "alice", "role": "member",
                                "password_hash": auth.hash_password("secret123")}}
        self.refresh_tokens = {}

    def get_user_by_username(self, tenant, username):
        u = self.users.get(username.lower())
        return u if u and u["tenant_id"] == tenant else None

    def get_user(self, uid):
        return next((u for u in self.users.values() if u["user_id"] == uid), None)

    def save_refresh(self, jti, uid, exp):
        self.refresh_tokens[jti] = False

    def refresh_valid(self, jti):
        return self.refresh_tokens.get(jti) is False

    def revoke_refresh(self, jti):
        self.refresh_tokens[jti] = True


def test_password_hash_roundtrip():
    h = auth.hash_password("pw")
    assert h != "pw" and auth.verify_password("pw", h) and not auth.verify_password("nope", h)


def test_login_and_claims_carry_tenant():
    s = FakeStore()
    user, tok = auth.login(s, "t1", "Alice", "secret123")
    p = auth.principal_from_access(tok["access_token"])
    assert (p.user_id, p.tenant_id, p.role) == ("u-alice", "t1", "member")


def test_bad_credentials_and_wrong_tenant_rejected():
    s = FakeStore()
    with pytest.raises(auth.AuthError):
        auth.login(s, "t1", "alice", "wrong")
    with pytest.raises(auth.AuthError):
        auth.login(s, "other-tenant", "alice", "secret123")
    with pytest.raises(auth.AuthError):
        auth.login(s, "t1", "ghost", "x")


def test_token_type_confusion_and_tampering_rejected():
    s = FakeStore()
    _, tok = auth.login(s, "t1", "alice", "secret123")
    with pytest.raises(auth.AuthError):
        auth.principal_from_access(tok["refresh_token"])       # refresh token is not an access token
    with pytest.raises(auth.AuthError):
        auth.principal_from_access(tok["access_token"][:-3] + "abc")
    with pytest.raises(auth.AuthError):
        auth.principal_from_access("garbage")


def test_refresh_rotates_and_reuse_fails():
    s = FakeStore()
    _, tok = auth.login(s, "t1", "alice", "secret123")
    _, new = auth.refresh(s, tok["refresh_token"])
    assert new["refresh_token"] != tok["refresh_token"]
    with pytest.raises(auth.AuthError):
        auth.refresh(s, tok["refresh_token"])                   # old one is single-use


def test_logout_revokes_refresh():
    s = FakeStore()
    _, tok = auth.login(s, "t1", "alice", "secret123")
    auth.logout(s, tok["refresh_token"])
    with pytest.raises(auth.AuthError):
        auth.refresh(s, tok["refresh_token"])


def test_expired_access_token(monkeypatch):
    monkeypatch.setattr(auth, "ACCESS_TTL", -5)
    s = FakeStore()
    _, tok = auth.login(s, "t1", "alice", "secret123")
    with pytest.raises(auth.AuthError) as e:
        auth.principal_from_access(tok["access_token"])
    assert "expired" in e.value.message.lower()
