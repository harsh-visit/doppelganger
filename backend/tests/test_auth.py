from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from uuid import UUID

from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.auth import AccountLoginThrottle, verify_login_password
from app.config import Settings
from app.main import create_app

_ORIGIN = "http://localhost:5173"
_PASSWORD = "Secure-test-password-2026"
_ADMIN_TOKEN = "test-admin-bootstrap-token"


def make_settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'auth.db'}",
        cors_origins=[_ORIGIN],
        session_cookie_secure=False,
        admin_bootstrap_token=SecretStr(_ADMIN_TOKEN),
    )


def register(
    client: TestClient,
    email: str,
    *,
    admin: bool = False,
) -> tuple[dict, str]:
    response = client.post(
        "/api/auth/register",
        headers={"Origin": _ORIGIN},
        json={
            "full_name": "Test User",
            "email": email,
            "password": _PASSWORD,
            "accepted_terms": True,
            **({"bootstrap_admin_token": _ADMIN_TOKEN} if admin else {}),
        },
    )
    return response.json(), response.headers.get("set-cookie", "")


def apply_csrf(client: TestClient, response_body: dict) -> None:
    client.headers.update(
        {
            "Origin": _ORIGIN,
            "X-CSRF-Token": response_body["csrf_token"],
        }
    )


def test_registration_uses_argon_hash_and_opaque_server_side_session(tmp_path) -> None:
    app = create_app(make_settings(tmp_path))
    client = TestClient(app)

    body, cookie = register(client, "Alice@Example.test", admin=True)

    assert body["user"]["email"] == "alice@example.test"
    assert body["user"]["platform_role"] == "admin"
    assert body["user"]["tenant_role"] == "owner"
    assert "HttpOnly" in cookie
    assert "SameSite=lax" in cookie
    session_token = client.cookies.get("doppelganger_session")
    assert session_token
    with app.state.database._connection() as connection:
        user = connection.execute(
            "SELECT email, password_hash FROM users WHERE id = ?",
            (body["user"]["id"],),
        ).fetchone()
        session = connection.execute(
            "SELECT token_hash, csrf_token_hash FROM sessions WHERE user_id = ?",
            (body["user"]["id"],),
        ).fetchone()

    assert user["email"] == "alice@example.test"
    assert user["password_hash"].startswith("$argon2id$")
    assert user["password_hash"] != _PASSWORD
    assert session["token_hash"] != session_token
    assert session["csrf_token_hash"] != body["csrf_token"]


def test_protected_routes_require_login_and_csrf(tmp_path) -> None:
    app = create_app(make_settings(tmp_path))
    client = TestClient(app)

    assert client.get("/api/conversations").status_code == 401
    body, _ = register(client, "regular@example.test")
    assert client.get("/api/conversations").status_code == 200
    assert (
        client.post(
            "/api/conversations",
            headers={"Origin": _ORIGIN},
            json={},
        ).status_code
        == 403
    )
    apply_csrf(client, body)
    assert client.post("/api/conversations", json={}).status_code == 201


def test_registration_rate_limit_is_applied_before_account_creation(tmp_path) -> None:
    settings = make_settings(tmp_path)
    settings.auth_rate_limit_per_minute = 1
    app = create_app(settings)
    client = TestClient(app)

    assert register(client, "limited@example.test")[0]["user"]["email"] == (
        "limited@example.test"
    )
    response = client.post(
        "/api/auth/register",
        headers={"Origin": _ORIGIN},
        json={
            "full_name": "Test User",
            "email": "limited@example.test",
            "password": _PASSWORD,
            "accepted_terms": True,
        },
    )
    assert response.status_code == 429
    with app.state.database._connection() as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM users WHERE email = ?",
            ("limited@example.test",),
        ).fetchone()[0] == 1


def test_account_login_throttle_uses_bounded_hmac_state_and_expires() -> None:
    now = [100.0]
    throttle = AccountLoginThrottle(
        secret_key=b"test-hmac-key",
        max_entries=2,
        failure_threshold=2,
        window_seconds=10,
        base_delay_seconds=1,
        max_delay_seconds=4,
        clock=lambda: now[0],
    )

    first, retry_after = throttle.reserve("private@example.test")
    second, retry_after = throttle.reserve("private@example.test")
    assert first is not None
    assert second is not None
    assert retry_after == 0
    rejected, retry_after = throttle.reserve("private@example.test")
    assert rejected is None
    assert retry_after == 1
    assert all("private@example.test" not in key for key in throttle._states)

    throttle.finalize(first, succeeded=False)
    throttle.finalize(second, succeeded=False)
    rejected, retry_after = throttle.reserve("private@example.test")
    assert rejected is None
    assert retry_after == 1

    now[0] += 1
    probe, retry_after = throttle.reserve("private@example.test")
    assert probe is not None
    assert retry_after == 0
    throttle.finalize(probe, succeeded=False)
    rejected, retry_after = throttle.reserve("private@example.test")
    assert rejected is None
    assert retry_after == 2

    now[0] += 10
    fresh, retry_after = throttle.reserve("private@example.test")
    assert fresh is not None
    assert retry_after == 0
    throttle.finalize(fresh, succeeded=True)
    assert len(throttle._states) == 0


def test_capacity_pressure_does_not_evict_active_account_protection() -> None:
    now = [100.0]
    throttle = AccountLoginThrottle(
        max_entries=1,
        failure_threshold=1,
        window_seconds=10,
        base_delay_seconds=2,
        max_delay_seconds=4,
        clock=lambda: now[0],
    )
    reservation, _ = throttle.reserve("blocked@example.test")
    assert reservation is not None
    throttle.finalize(reservation, succeeded=False)

    rejected, retry_after = throttle.reserve("new@example.test")
    assert rejected is None
    assert retry_after == 1
    still_blocked, retry_after = throttle.reserve("blocked@example.test")
    assert still_blocked is None
    assert retry_after == 2
    assert len(throttle._states) == 1

    now[0] += 2
    probe, _ = throttle.reserve("blocked@example.test")
    assert probe is not None
    rejected, _ = throttle.reserve("new@example.test")
    assert rejected is None
    throttle.finalize(probe, succeeded=True)
    allowed, _ = throttle.reserve("new@example.test")
    assert allowed is not None
    throttle.finalize(allowed, succeeded=True)


def test_login_failures_accumulate_across_ips_without_throttling_other_accounts(
    tmp_path,
    monkeypatch,
) -> None:
    settings = make_settings(tmp_path)
    settings.auth_rate_limit_per_minute = 100
    app = create_app(settings)
    monkeypatch.setattr(
        "app.auth._ACCOUNT_LOGIN_THROTTLE",
        AccountLoginThrottle(failure_threshold=2, base_delay_seconds=1),
    )
    first_email = "first-login@example.test"
    second_email = "second-login@example.test"
    register(TestClient(app, client=("192.0.2.10", 1234)), first_email)
    register(TestClient(app, client=("192.0.2.10", 1234)), second_email)

    def login_from(ip: str, email: str):
        return TestClient(app, client=(ip, 1234)).post(
            "/api/auth/login",
            headers={"Origin": _ORIGIN},
            json={"email": email, "password": "wrong password"},
        )

    assert login_from("192.0.2.11", first_email).status_code == 401
    assert login_from("192.0.2.12", first_email).status_code == 401
    blocked = login_from("192.0.2.13", first_email)
    assert blocked.status_code == 429
    assert blocked.json()["detail"] == "Invalid email or password."
    assert blocked.headers["retry-after"] == "1"
    assert login_from("192.0.2.13", second_email).status_code == 401


def test_concurrent_failed_logins_reserve_threshold_across_different_ips(
    tmp_path,
    monkeypatch,
) -> None:
    settings = make_settings(tmp_path)
    settings.auth_rate_limit_per_minute = 100
    app = create_app(settings)
    monkeypatch.setattr(
        "app.auth._ACCOUNT_LOGIN_THROTTLE",
        AccountLoginThrottle(failure_threshold=2, base_delay_seconds=1),
    )
    email = "parallel-login@example.test"
    register(TestClient(app, client=("192.0.2.40", 1234)), email)
    entered_verification = Event()
    release_verification = Event()
    verify_lock = Lock()
    verification_count = 0

    def blocked_verification(user, password):
        nonlocal verification_count
        with verify_lock:
            verification_count += 1
            if verification_count >= 2:
                entered_verification.set()
        if not release_verification.wait(5):
            raise RuntimeError("Test did not release password verification.")
        return False

    monkeypatch.setattr("app.main.verify_login_password", blocked_verification)

    def login_from(ip: str):
        return TestClient(app, client=(ip, 1234)).post(
            "/api/auth/login",
            headers={"Origin": _ORIGIN},
            json={"email": email, "password": "wrong password"},
        )

    with ThreadPoolExecutor(max_workers=3) as executor:
        first = executor.submit(login_from, "192.0.2.41")
        second = executor.submit(login_from, "192.0.2.42")
        assert entered_verification.wait(5)
        third = executor.submit(login_from, "192.0.2.43")
        try:
            third_response = third.result(timeout=2)
        finally:
            release_verification.set()
        assert first.result(timeout=5).status_code == 401
        assert second.result(timeout=5).status_code == 401

    assert third_response.status_code == 429
    assert verification_count == 2


def test_successful_login_resets_account_failed_login_state(tmp_path, monkeypatch) -> None:
    now = [100.0]
    settings = make_settings(tmp_path)
    settings.auth_rate_limit_per_minute = 100
    app = create_app(settings)
    monkeypatch.setattr(
        "app.auth._ACCOUNT_LOGIN_THROTTLE",
        AccountLoginThrottle(
            failure_threshold=1,
            window_seconds=300,
            base_delay_seconds=2,
            max_delay_seconds=4,
            clock=lambda: now[0],
        ),
    )
    email = "reset-login@example.test"
    register(TestClient(app, client=("192.0.2.20", 1234)), email)

    def login_from(ip: str, password: str):
        return TestClient(app, client=(ip, 1234)).post(
            "/api/auth/login",
            headers={"Origin": _ORIGIN},
            json={"email": email, "password": password},
        )

    assert login_from("192.0.2.21", "wrong password").status_code == 401
    assert login_from("192.0.2.22", _PASSWORD).status_code == 429
    now[0] += 2
    assert login_from("192.0.2.22", _PASSWORD).status_code == 200
    assert login_from("192.0.2.23", "wrong password").status_code == 401
    assert login_from("192.0.2.24", "wrong password").status_code == 429


def test_exception_during_password_verification_releases_reservation(
    tmp_path,
    monkeypatch,
) -> None:
    settings = make_settings(tmp_path)
    settings.auth_rate_limit_per_minute = 100
    app = create_app(settings)
    monkeypatch.setattr(
        "app.auth._ACCOUNT_LOGIN_THROTTLE",
        AccountLoginThrottle(failure_threshold=1),
    )
    email = "verification-error@example.test"
    register(TestClient(app, client=("192.0.2.25", 1234)), email)
    client = TestClient(app, client=("192.0.2.26", 1234), raise_server_exceptions=False)

    def fail_verification(user, password):
        raise RuntimeError("verification failed unexpectedly")

    monkeypatch.setattr("app.main.verify_login_password", fail_verification)
    response = client.post(
        "/api/auth/login",
        headers={"Origin": _ORIGIN},
        json={"email": email, "password": "wrong password"},
    )
    assert response.status_code == 500

    monkeypatch.setattr("app.main.verify_login_password", verify_login_password)
    response = client.post(
        "/api/auth/login",
        headers={"Origin": _ORIGIN},
        json={"email": email, "password": "wrong password"},
    )
    assert response.status_code == 401


def test_existing_ip_login_throttle_remains_enforced(tmp_path, monkeypatch) -> None:
    settings = make_settings(tmp_path)
    settings.auth_rate_limit_per_minute = 1
    app = create_app(settings)
    monkeypatch.setattr(
        "app.auth._ACCOUNT_LOGIN_THROTTLE",
        AccountLoginThrottle(failure_threshold=100),
    )
    email = "ip-limit@example.test"
    register(TestClient(app, client=("192.0.2.30", 1234)), email)

    def login():
        return TestClient(app, client=("192.0.2.31", 1234)).post(
            "/api/auth/login",
            headers={"Origin": _ORIGIN},
            json={"email": email, "password": "wrong password"},
        )

    assert login().status_code == 401
    assert login().status_code == 429


def test_users_cannot_list_read_or_continue_another_users_conversation(tmp_path) -> None:
    app = create_app(make_settings(tmp_path))
    alice = TestClient(app)
    alice_body, _ = register(alice, "alice@example.test")
    apply_csrf(alice, alice_body)
    created = alice.post("/api/conversations", json={"title": "Private"}).json()
    conversation_id = created["id"]

    bob = TestClient(app)
    bob_body, _ = register(bob, "bob@example.test")
    apply_csrf(bob, bob_body)

    assert bob.get("/api/conversations").json() == []
    assert bob.get(f"/api/conversations/{conversation_id}").status_code == 404
    response = bob.post(
        "/api/chat",
        json={"conversation_id": conversation_id, "message": "Read this"},
    )
    assert response.status_code == 404
    with app.state.database._connection() as connection:
        owner = connection.execute(
            "SELECT owner_user_id, tenant_id FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
    assert UUID(owner["owner_user_id"]) == UUID(alice_body["user"]["id"])
    assert UUID(owner["tenant_id"]) == UUID(alice_body["user"]["tenant_id"])


def test_login_logout_and_password_change_rotate_and_revoke_sessions(tmp_path) -> None:
    app = create_app(make_settings(tmp_path))
    client = TestClient(app)
    register(client, "account@example.test")
    client.cookies.clear()

    login_response = client.post(
        "/api/auth/login",
        headers={"Origin": _ORIGIN},
        json={"email": "ACCOUNT@example.test", "password": _PASSWORD},
    )
    assert login_response.status_code == 200
    body = login_response.json()
    apply_csrf(client, body)

    password_response = client.post(
        "/api/auth/password",
        json={
            "current_password": _PASSWORD,
            "new_password": "New-secure-password-2026",
        },
    )
    assert password_response.status_code == 200
    new_body = password_response.json()
    apply_csrf(client, new_body)

    logout_response = client.post("/api/auth/logout")
    assert logout_response.status_code == 204
    assert client.get("/api/conversations").status_code == 401
    old_password_response = client.post(
        "/api/auth/login",
        headers={"Origin": _ORIGIN},
        json={"email": "account@example.test", "password": _PASSWORD},
    )
    assert old_password_response.status_code == 401


def test_non_admin_cannot_trigger_provider_health_and_bootstrap_is_one_time(tmp_path) -> None:
    app = create_app(make_settings(tmp_path))
    first = TestClient(app)
    first_body, _ = register(first, "first@example.test", admin=True)
    apply_csrf(first, first_body)
    second = TestClient(app)
    second_body, _ = register(second, "second@example.test", admin=True)
    apply_csrf(second, second_body)

    assert first_body["user"]["platform_role"] == "admin"
    assert second_body["user"]["platform_role"] == "user"
    assert second.post("/api/providers/missing/health").status_code == 403
    assert first.post("/api/providers/missing/health").status_code == 404


def test_account_deletion_removes_personal_data_and_revokes_session(tmp_path) -> None:
    app = create_app(make_settings(tmp_path))
    client = TestClient(app)
    body, _ = register(client, "delete@example.test")
    apply_csrf(client, body)
    conversation = client.post("/api/conversations", json={}).json()
    response = client.post(
        "/api/auth/account/delete",
        json={"email": "delete@example.test", "password": _PASSWORD},
    )

    assert response.status_code == 204
    assert client.get("/api/conversations").status_code == 401
    with app.state.database._connection() as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM users WHERE id = ?",
            (body["user"]["id"],),
        ).fetchone()[0] == 0
        assert connection.execute(
            "SELECT COUNT(*) FROM conversations WHERE id = ?",
            (conversation["id"],),
        ).fetchone()[0] == 0

