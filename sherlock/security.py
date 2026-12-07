"""Password hashing (scrypt) and opaque session tokens (stored hashed)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from sherlock.config import get_settings
from sherlock.models import AuthSession, User

SCRYPT = dict(n=2 ** 14, r=8, p=1, dklen=32)


def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(pw.encode(), salt=salt, **SCRYPT)
    return "scrypt$" + base64.b64encode(salt).decode() + "$" + base64.b64encode(dk).decode()


def check_password(pw: str, stored: str) -> bool:
    try:
        _, salt_b64, dk_b64 = stored.split("$")
        dk = hashlib.scrypt(pw.encode(), salt=base64.b64decode(salt_b64), **SCRYPT)
        return hmac.compare_digest(dk, base64.b64decode(dk_b64))
    except Exception:
        return False


def validate_password(pw: str) -> str | None:
    if len(pw) < 10:
        return "password must be at least 10 characters"
    return None


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(s: Session, user: User) -> str:
    token = secrets.token_urlsafe(32)
    s.add(AuthSession(token_hash=_token_hash(token), user_id=user.id,
                      expires_at=datetime.now(timezone.utc) + timedelta(hours=get_settings().session_hours)))
    return token


def user_for_token(s: Session, token: str) -> User | None:
    if not token:
        return None
    sess = s.scalars(select(AuthSession).where(AuthSession.token_hash == _token_hash(token))).first()
    if not sess:
        return None
    exp = sess.expires_at if sess.expires_at.tzinfo else sess.expires_at.replace(tzinfo=timezone.utc)
    if exp < datetime.now(timezone.utc):
        s.delete(sess)
        return None
    user = s.get(User, sess.user_id)
    return user if user and user.active else None


def revoke(s: Session, token: str) -> None:
    sess = s.scalars(select(AuthSession).where(AuthSession.token_hash == _token_hash(token))).first()
    if sess:
        s.delete(sess)
