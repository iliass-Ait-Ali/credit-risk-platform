"""Accounts and sessions for the CrediFlow portal - standard library only.

- passwords: salted **scrypt**, constant-time comparison;
- sessions: a random 256-bit token in an ``HttpOnly`` cookie; the database holds
  only its SHA-256, so a leaked table cannot be replayed as a login;
- brute force: five consecutive failures lock the account for 15 minutes, and an
  unknown email costs the same work as a wrong password, so the response cannot
  be used to discover which emails have accounts;
- CSRF: ``SameSite=Lax`` plus a mandatory custom header on every state-changing
  request, which a cross-site form cannot set.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
from datetime import UTC, datetime, timedelta

from database.portal_models import PortalSession, PortalUser, as_utc
from fastapi import HTTPException, Request, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

SESSION_COOKIE = "crediflow_session"
SESSION_TTL = timedelta(days=7)
CSRF_HEADER = "x-crediflow-client"
LOCKOUT_THRESHOLD = 5
LOCKOUT_DURATION = timedelta(minutes=15)
MIN_PASSWORD_LENGTH = 8

_SCRYPT_N, _SCRYPT_R, _SCRYPT_P, _SCRYPT_LEN = 2**14, 8, 1, 32
_DUMMY_HASH: str | None = None


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_LEN,
    )
    encode = lambda raw: base64.b64encode(raw).decode("ascii")  # noqa: E731
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${encode(salt)}${encode(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_b64, digest_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        salt, expected = base64.b64decode(salt_b64), base64.b64decode(digest_b64)
        candidate = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(expected),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(candidate, expected)


def _dummy_hash() -> str:
    global _DUMMY_HASH
    if _DUMMY_HASH is None:
        _DUMMY_HASH = hash_password(secrets.token_urlsafe(16))
    return _DUMMY_HASH


def normalise_email(email: str) -> str:
    return email.strip().lower()


def authenticate(db: Session, email: str, password: str) -> PortalUser:
    """Return the user or raise 401/429 with one deliberately uniform message."""
    invalid = HTTPException(status_code=401, detail="Invalid email or password.")
    user = db.scalar(select(PortalUser).where(PortalUser.email == normalise_email(email)))
    if user is None:
        verify_password(password, _dummy_hash())  # equalise timing
        raise invalid
    now = datetime.now(UTC)
    locked_until = as_utc(user.locked_until)
    if locked_until and locked_until > now:
        raise HTTPException(
            status_code=429, detail="Too many failed attempts. Try again in a few minutes."
        )
    if not verify_password(password, user.password_hash):
        user.failed_logins += 1
        if user.failed_logins >= LOCKOUT_THRESHOLD:
            user.locked_until = now + LOCKOUT_DURATION
            user.failed_logins = 0
        db.commit()  # the counter must survive the 401
        raise invalid
    user.failed_logins = 0
    user.locked_until = None
    return user


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def start_session(db: Session, user: PortalUser, response: Response, secure: bool) -> None:
    token = secrets.token_urlsafe(32)
    db.add(
        PortalSession(
            id=_digest(token), user_id=user.id, expires_at=datetime.now(UTC) + SESSION_TTL
        )
    )
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=int(SESSION_TTL.total_seconds()),
        httponly=True,
        samesite="lax",
        secure=secure,
        path="/",
    )


def end_session(db: Session, request: Request, response: Response) -> None:
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        session = db.get(PortalSession, _digest(token))
        if session is not None:
            db.delete(session)
    response.delete_cookie(SESSION_COOKIE, path="/")


def require_user(db: Session, request: Request) -> PortalUser:
    token = request.cookies.get(SESSION_COOKIE)
    unauthorised = HTTPException(status_code=401, detail="Please sign in.")
    if not token:
        raise unauthorised
    session = db.get(PortalSession, _digest(token))
    if session is None or as_utc(session.expires_at) <= datetime.now(UTC):
        raise unauthorised
    user = db.get(PortalUser, session.user_id)
    if user is None:
        raise unauthorised
    return user


def require_csrf_header(request: Request) -> None:
    """State-changing requests must carry a header a cross-site form cannot send."""
    if request.method not in ("GET", "HEAD", "OPTIONS") and CSRF_HEADER not in request.headers:
        raise HTTPException(status_code=403, detail="Missing client header.")
