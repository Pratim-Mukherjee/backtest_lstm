from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from fractaledge.auth import initialize_auth_db, router


def create_client(monkeypatch, tmp_path):
    monkeypatch.setenv("FRACTALEDGE_AUTH_DB", str(tmp_path / "accounts.sqlite3"))
    monkeypatch.setenv("FRACTALEDGE_ALLOWED_ORIGINS", "http://testserver")
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_registration_profile_csrf_and_logout(monkeypatch, tmp_path):
    client = create_client(monkeypatch, tmp_path)
    origin = {"Origin": "http://testserver"}
    response = client.post(
        "/api/auth/register",
        headers=origin,
        json={
            "email": "Researcher@example.com",
            "password": "use-a-long-unique-password",
            "display_name": "Researcher",
        },
    )

    assert response.status_code == 201
    assert response.headers["cache-control"] == "no-store"
    session_cookie = response.cookies.get("fractaledge_session")
    assert session_cookie
    assert session_cookie not in response.text
    assert "httponly" in response.headers["set-cookie"].lower()
    csrf_token = response.json()["csrf_token"]

    profile = client.patch(
        "/api/auth/profile",
        headers={**origin, "X-CSRF-Token": csrf_token},
        json={
            "display_name": "Market Researcher",
            "risk_profile": "balanced",
            "watchlist": ["reliance", "TCS"],
        },
    )
    assert profile.status_code == 200
    assert profile.json()["user"]["email"] == "researcher@example.com"
    assert profile.json()["user"]["watchlist"] == ["RELIANCE", "TCS"]

    rejected = client.patch(
        "/api/auth/profile",
        headers=origin,
        json={"display_name": "Attacker", "watchlist": []},
    )
    assert rejected.status_code == 403

    signed_out = client.post(
        "/api/auth/logout",
        headers={**origin, "X-CSRF-Token": csrf_token},
        json={},
    )
    assert signed_out.status_code == 200
    assert client.get("/api/auth/me").status_code == 401
    signed_in = client.post(
        "/api/auth/login",
        headers=origin,
        json={"email": "researcher@example.com", "password": "use-a-long-unique-password"},
    )
    assert signed_in.status_code == 200
    assert client.get("/api/auth/me").status_code == 200


def test_auth_rejects_untrusted_origins(monkeypatch, tmp_path):
    client = create_client(monkeypatch, tmp_path)
    response = client.post(
        "/api/auth/register",
        headers={"Origin": "https://attacker.example"},
        json={
            "email": "researcher@example.com",
            "password": "use-a-long-unique-password",
            "display_name": "Researcher",
        },
    )
    assert response.status_code == 403


def test_production_requires_secure_session_cookies(monkeypatch, tmp_path):
    monkeypatch.setenv("FRACTALEDGE_AUTH_DB", str(tmp_path / "accounts.sqlite3"))
    monkeypatch.setenv("FRACTALEDGE_ENV", "production")
    monkeypatch.setenv("FRACTALEDGE_COOKIE_SECURE", "false")

    with pytest.raises(RuntimeError, match="COOKIE_SECURE=true"):
        initialize_auth_db()


def test_production_registration_is_disabled_by_default(monkeypatch, tmp_path):
    client = create_client(monkeypatch, tmp_path)
    monkeypatch.setenv("FRACTALEDGE_ENV", "production")
    response = client.post(
        "/api/auth/register",
        headers={"Origin": "http://testserver"},
        json={
            "email": "researcher@example.com",
            "password": "use-a-long-unique-password",
            "display_name": "Researcher",
        },
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "Public registration is not enabled."
