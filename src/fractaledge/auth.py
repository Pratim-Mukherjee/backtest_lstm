"""Local SQLite-backed accounts and opaque server-side sessions."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/auth", tags=["authentication"])
COOKIE_NAME = "fractaledge_session"
SESSION_SECONDS = 7 * 24 * 60 * 60
PASSWORD_ITERATIONS = 600_000
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
SYMBOL_RE = re.compile(r"^[A-Z0-9&.-]{1,20}$")


class RegisterRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=12, max_length=128)
    display_name: str = Field(min_length=1, max_length=60)


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class ProfileRequest(BaseModel):
    display_name: str = Field(min_length=1, max_length=60)
    risk_profile: Literal["conservative", "balanced", "growth"] = "balanced"
    watchlist: list[str] = Field(default_factory=list, max_length=20)


def _db_path() -> Path:
    value = os.environ.get("FRACTALEDGE_AUTH_DB", "data/fractaledge-auth.sqlite3")
    path = Path(value)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(_db_path(), timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_auth_db() -> None:
    _cookie_settings()
    with _connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                email TEXT NOT NULL UNIQUE,
                display_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                risk_profile TEXT NOT NULL DEFAULT 'balanced',
                watchlist_json TEXT NOT NULL DEFAULT '[]',
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                csrf_token TEXT NOT NULL,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS login_attempts (
                key TEXT PRIMARY KEY,
                attempts INTEGER NOT NULL,
                window_started INTEGER NOT NULL,
                locked_until INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS sessions_expiry ON sessions(expires_at);
            """
        )


def _password_hash(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS
    )
    return f"pbkdf2_sha256${PASSWORD_ITERATIONS}${salt.hex()}${digest.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, rounds, salt_hex, digest_hex = stored.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(rounds)
        )
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


_DUMMY_PASSWORD_HASH = _password_hash(secrets.token_urlsafe(32))


def _normalize_email(email: str) -> str:
    normalized = email.strip().casefold()
    if not EMAIL_RE.fullmatch(normalized):
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    return normalized


def _origin_allowed(request: Request) -> bool:
    origin = request.headers.get("origin", "").rstrip("/")
    configured = os.environ.get(
        "FRACTALEDGE_ALLOWED_ORIGINS",
        "http://localhost:8000,http://127.0.0.1:8000",
    )
    allowed = {entry.strip().rstrip("/") for entry in configured.split(",") if entry.strip()}
    return bool(origin) and origin in allowed


def _require_origin(request: Request) -> None:
    if not _origin_allowed(request):
        raise HTTPException(status_code=403, detail="Origin is not allowed.")


def _cookie_settings() -> tuple[bool, str, str | None]:
    secure = os.environ.get("FRACTALEDGE_COOKIE_SECURE", "false").casefold() == "true"
    same_site = os.environ.get("FRACTALEDGE_COOKIE_SAMESITE", "lax").casefold()
    domain = os.environ.get("FRACTALEDGE_COOKIE_DOMAIN")
    production = os.environ.get("FRACTALEDGE_ENV", "development").casefold() == "production"
    if same_site not in {"lax", "strict", "none"}:
        raise RuntimeError("FRACTALEDGE_COOKIE_SAMESITE must be lax, strict, or none.")
    if production and not secure:
        raise RuntimeError("Production authentication requires FRACTALEDGE_COOKIE_SECURE=true.")
    if same_site == "none" and not secure:
        raise RuntimeError("SameSite=None requires FRACTALEDGE_COOKIE_SECURE=true.")
    return secure, same_site, domain


def _set_session_cookie(response: Response, token: str) -> None:
    secure, same_site, domain = _cookie_settings()
    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=SESSION_SECONDS,
        httponly=True,
        secure=secure,
        samesite=same_site,
        path="/",
        domain=domain,
    )


def _disable_caching(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"


def _public_user(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "email": row["email"],
        "display_name": row["display_name"],
        "risk_profile": row["risk_profile"],
        "watchlist": json.loads(row["watchlist_json"]),
        "created_at": row["created_at"],
    }


def _new_session(user_id: int) -> tuple[str, str]:
    token = secrets.token_urlsafe(32)
    csrf_token = secrets.token_urlsafe(32)
    now = int(time.time())
    with _connect() as connection:
        connection.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        connection.execute(
            "INSERT INTO sessions(token_hash, csrf_token, user_id, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                hashlib.sha256(token.encode()).hexdigest(),
                csrf_token,
                user_id,
                now,
                now + SESSION_SECONDS,
            ),
        )
    return token, csrf_token


def _get_session(request: Request) -> sqlite3.Row | None:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        return None
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    now = int(time.time())
    with _connect() as connection:
        return connection.execute(
            "SELECT sessions.csrf_token, users.* FROM sessions "
            "JOIN users ON users.id = sessions.user_id "
            "WHERE sessions.token_hash = ? AND sessions.expires_at > ?",
            (token_hash, now),
        ).fetchone()


def _csrf_matches(request: Request, session: sqlite3.Row) -> bool:
    supplied = request.headers.get("x-csrf-token", "")
    return bool(supplied) and hmac.compare_digest(supplied, session["csrf_token"])


def _attempt_key(request: Request, email: str) -> str:
    address = request.client.host if request.client else "unknown"
    return hashlib.sha256(f"{email}\0{address}".encode()).hexdigest()


def _check_login_limit(request: Request, email: str) -> str:
    key = _attempt_key(request, email)
    now = int(time.time())
    with _connect() as connection:
        row = connection.execute(
            "SELECT attempts, window_started, locked_until FROM login_attempts WHERE key = ?",
            (key,),
        ).fetchone()
    if row and row["locked_until"] > now:
        raise HTTPException(status_code=429, detail="Too many attempts. Try again later.")
    return key


def _record_login_failure(key: str) -> None:
    now = int(time.time())
    with _connect() as connection:
        row = connection.execute(
            "SELECT attempts, window_started FROM login_attempts WHERE key = ?", (key,)
        ).fetchone()
        if row is None or now - row["window_started"] >= 900:
            attempts, started = 1, now
        else:
            attempts, started = row["attempts"] + 1, row["window_started"]
        locked_until = now + 900 if attempts >= 8 else 0
        connection.execute(
            "INSERT INTO login_attempts(key, attempts, window_started, locked_until) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(key) DO UPDATE SET "
            "attempts=excluded.attempts, window_started=excluded.window_started, "
            "locked_until=excluded.locked_until",
            (key, attempts, started, locked_until),
        )


def _clear_login_failures(key: str) -> None:
    with _connect() as connection:
        connection.execute("DELETE FROM login_attempts WHERE key = ?", (key,))


@router.post("/register", status_code=201)
def register(body: RegisterRequest, request: Request, response: Response) -> dict:
    _require_origin(request)
    _disable_caching(response)
    if (
        os.environ.get("FRACTALEDGE_ENV", "development").casefold() == "production"
        and os.environ.get("FRACTALEDGE_ALLOW_REGISTRATION", "false").casefold() != "true"
    ):
        raise HTTPException(status_code=503, detail="Public registration is not enabled.")
    initialize_auth_db()
    email = _normalize_email(body.email)
    display_name = body.display_name.strip()
    if not display_name:
        raise HTTPException(status_code=422, detail="Display name cannot be blank.")
    now = int(time.time())
    try:
        with _connect() as connection:
            cursor = connection.execute(
                "INSERT INTO users(email, display_name, password_hash, created_at) "
                "VALUES (?, ?, ?, ?)",
                (email, display_name, _password_hash(body.password), now),
            )
            user_id = cursor.lastrowid
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Unable to create this account.") from exc
    token, csrf_token = _new_session(user_id)
    _set_session_cookie(response, token)
    with _connect() as connection:
        user = connection.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return {"user": _public_user(user), "csrf_token": csrf_token}


@router.post("/login")
def login(body: LoginRequest, request: Request, response: Response) -> dict:
    _require_origin(request)
    _disable_caching(response)
    initialize_auth_db()
    email = _normalize_email(body.email)
    key = _check_login_limit(request, email)
    with _connect() as connection:
        user = connection.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    stored_hash = user["password_hash"] if user is not None else _DUMMY_PASSWORD_HASH
    valid_password = _verify_password(body.password, stored_hash)
    if user is None or not valid_password:
        _record_login_failure(key)
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")
    _clear_login_failures(key)
    token, csrf_token = _new_session(user["id"])
    _set_session_cookie(response, token)
    return {"user": _public_user(user), "csrf_token": csrf_token}


@router.get("/me")
def me(request: Request, response: Response) -> dict:
    _disable_caching(response)
    initialize_auth_db()
    session = _get_session(request)
    if session is None:
        raise HTTPException(status_code=401, detail="Sign in required.")
    return {"user": _public_user(session), "csrf_token": session["csrf_token"]}


@router.patch("/profile")
def update_profile(body: ProfileRequest, request: Request, response: Response) -> dict:
    _disable_caching(response)
    initialize_auth_db()
    session = _get_session(request)
    if session is None:
        raise HTTPException(status_code=401, detail="Sign in required.")
    _require_origin(request)
    if not _csrf_matches(request, session):
        raise HTTPException(status_code=403, detail="Invalid CSRF token.")
    display_name = body.display_name.strip()
    if not display_name:
        raise HTTPException(status_code=422, detail="Display name cannot be blank.")
    watchlist = []
    for symbol in body.watchlist:
        normalized = symbol.strip().upper()
        if not SYMBOL_RE.fullmatch(normalized):
            raise HTTPException(status_code=422, detail=f"Invalid symbol: {symbol}")
        if normalized not in watchlist:
            watchlist.append(normalized)
    with _connect() as connection:
        connection.execute(
            "UPDATE users SET display_name = ?, risk_profile = ?, watchlist_json = ? WHERE id = ?",
            (display_name, body.risk_profile, json.dumps(watchlist), session["id"]),
        )
        user = connection.execute("SELECT * FROM users WHERE id = ?", (session["id"],)).fetchone()
    return {"user": _public_user(user)}


@router.post("/logout")
def logout(request: Request, response: Response) -> dict:
    _disable_caching(response)
    token = request.cookies.get(COOKIE_NAME)
    if token:
        session = _get_session(request)
        if session is not None:
            _require_origin(request)
            if not _csrf_matches(request, session):
                raise HTTPException(status_code=403, detail="Invalid CSRF token.")
        with _connect() as connection:
            connection.execute(
                "DELETE FROM sessions WHERE token_hash = ?",
                (hashlib.sha256(token.encode()).hexdigest(),),
            )
    response.delete_cookie(COOKIE_NAME, path="/", domain=os.environ.get("FRACTALEDGE_COOKIE_DOMAIN"))
    return {"ok": True}
