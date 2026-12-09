import hashlib
import hmac
import math
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from threading import Lock
from typing import Annotated
from uuid import UUID, uuid4

from argon2 import PasswordHasher, exceptions
from fastapi import Depends, HTTPException, Request
from starlette.responses import Response

from app.config import Settings
from app.database import Database

_PASSWORD_HASHER = PasswordHasher(time_cost=2, memory_cost=19456, parallelism=1)
_AUTH_RATE_WINDOW = timedelta(minutes=1)
_ACCOUNT_LOGIN_WINDOW_SECONDS = 300.0
_ACCOUNT_LOGIN_FAILURE_THRESHOLD = 5
_ACCOUNT_LOGIN_BASE_DELAY_SECONDS = 1.0
_ACCOUNT_LOGIN_MAX_DELAY_SECONDS = 60.0
_ACCOUNT_LOGIN_MAX_ENTRIES = 10_000
_DUMMY_PASSWORD_HASH = _PASSWORD_HASHER.hash(secrets.token_urlsafe(32))


@dataclass(frozen=True, slots=True)
class Principal:
    user_id: UUID
    email: str
    tenant_id: UUID
    tenant_role: str
    platform_role: str
    session_id: UUID
    session_token_hash: str
    csrf_token_hash: str


@dataclass(slots=True)
class _AccountLoginFailures:
    count: int
    window_started_at: float
    blocked_until: float
    reservations: set[UUID]


@dataclass(frozen=True, slots=True)
class AccountLoginReservation:
    account_key: str
    reservation_id: UUID


class AccountLoginThrottle:
    """Reject new accounts at capacity rather than evicting active protections.

    Capacity pressure can temporarily reject logins for previously unseen accounts.
    Multiple instances require shared atomic storage and a shared HMAC key.
    """

    def __init__(
        self,
        *,
        secret_key: bytes | None = None,
        max_entries: int = _ACCOUNT_LOGIN_MAX_ENTRIES,
        failure_threshold: int = _ACCOUNT_LOGIN_FAILURE_THRESHOLD,
        window_seconds: float = _ACCOUNT_LOGIN_WINDOW_SECONDS,
        base_delay_seconds: float = _ACCOUNT_LOGIN_BASE_DELAY_SECONDS,
        max_delay_seconds: float = _ACCOUNT_LOGIN_MAX_DELAY_SECONDS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if (
            max_entries < 1
            or failure_threshold < 1
            or window_seconds <= 0
            or base_delay_seconds <= 0
            or max_delay_seconds < base_delay_seconds
        ):
            raise ValueError("Invalid account login throttle configuration.")
        self._secret_key = secret_key or secrets.token_bytes(32)
        self._max_entries = max_entries
        self._failure_threshold = failure_threshold
        self._window_seconds = window_seconds
        self._base_delay_seconds = base_delay_seconds
        self._max_delay_seconds = max_delay_seconds
        self._clock = clock or time.monotonic
        self._states: dict[str, _AccountLoginFailures] = {}
        self._lock = Lock()

    def reserve(
        self,
        normalized_email: str,
    ) -> tuple[AccountLoginReservation | None, int]:
        key = self._account_key(normalized_email)
        now = self._clock()
        with self._lock:
            self._remove_expired(now)
            state = self._states.get(key)
            if state is None:
                if len(self._states) >= self._max_entries:
                    return None, 1
                state = _AccountLoginFailures(0, now, 0.0, set())
                self._states[key] = state

            if (
                now - state.window_started_at >= self._window_seconds
                and now >= state.blocked_until
            ):
                state.count = 0
                state.window_started_at = now
                state.blocked_until = 0.0

            if state.blocked_until > now:
                return None, math.ceil(state.blocked_until - now)
            pending_count = len(state.reservations)
            at_threshold = state.count + pending_count >= self._failure_threshold
            if at_threshold and not (state.count >= self._failure_threshold and not pending_count):
                return None, max(
                    1,
                    math.ceil(state.blocked_until - now),
                )

            reservation_id = uuid4()
            state.reservations.add(reservation_id)
            return AccountLoginReservation(key, reservation_id), 0

    def finalize(
        self,
        reservation: AccountLoginReservation,
        *,
        succeeded: bool | None,
    ) -> None:
        now = self._clock()
        with self._lock:
            state = self._states.get(reservation.account_key)
            if state is None or reservation.reservation_id not in state.reservations:
                return
            state.reservations.remove(reservation.reservation_id)
            if succeeded is True:
                state.count = 0
                state.window_started_at = now
                state.blocked_until = 0.0
            elif succeeded is False:
                if now - state.window_started_at >= self._window_seconds:
                    state.count = 0
                    state.window_started_at = now
                    state.blocked_until = 0.0
                state.count += 1
                if state.count >= self._failure_threshold:
                    delay_exponent = min(
                        state.count - self._failure_threshold,
                        16,
                    )
                    delay = min(
                        self._base_delay_seconds * (2**delay_exponent),
                        self._max_delay_seconds,
                    )
                    state.blocked_until = now + delay
            remove_state = succeeded is True or (succeeded is None and state.count == 0)
            if remove_state and not state.reservations:
                self._states.pop(reservation.account_key, None)

    def _account_key(self, normalized_email: str) -> str:
        return hmac.new(
            self._secret_key,
            normalized_email.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def _remove_expired(self, now: float) -> None:
        expired = [
            key
            for key, state in self._states.items()
            if now - state.window_started_at >= self._window_seconds
            and now >= state.blocked_until
            and not state.reservations
        ]
        for key in expired:
            self._states.pop(key, None)


_ACCOUNT_LOGIN_THROTTLE = AccountLoginThrottle()


def reserve_login_attempt(
    normalized_email: str,
) -> tuple[AccountLoginReservation | None, int]:
    return _ACCOUNT_LOGIN_THROTTLE.reserve(normalized_email)


def finalize_login_attempt(
    reservation: AccountLoginReservation,
    *,
    succeeded: bool | None,
) -> None:
    _ACCOUNT_LOGIN_THROTTLE.finalize(reservation, succeeded=succeeded)


def normalize_email(email: str) -> str:
    normalized = email.strip().casefold()
    if (
        len(normalized) > 254
        or normalized.count("@") != 1
        or any(char.isspace() for char in normalized)
        or normalized.startswith("@")
        or normalized.endswith("@")
    ):
        raise HTTPException(status_code=422, detail="A valid email address is required.")
    local, domain = normalized.rsplit("@", 1)
    if not local or "." not in domain or domain.startswith(".") or domain.endswith("."):
        raise HTTPException(status_code=422, detail="A valid email address is required.")
    return normalized


def hash_password(password: str) -> str:
    return _PASSWORD_HASHER.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _PASSWORD_HASHER.verify(password_hash, password)
    except exceptions.VerificationError:
        return False


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def check_auth_rate_limit(
    request: Request,
    email: str,
    database: Database,
    settings: Settings,
) -> None:
    now = datetime.now(UTC)
    address = request.client.host if request.client is not None else "unknown"
    now_text = now.isoformat()
    window_start = (now - _AUTH_RATE_WINDOW).isoformat()
    buckets = (
        (token_hash(f"email:{email}:ip:{address}"), settings.auth_rate_limit_per_minute),
        (token_hash(f"ip:{address}"), settings.auth_rate_limit_per_minute * 5),
    )
    for bucket, limit in buckets:
        if not database.consume_auth_rate_limit(bucket, now_text, window_start, limit):
            raise HTTPException(
                status_code=429,
                detail="Too many authentication attempts. Try again shortly.",
                headers={"Retry-After": str(int(_AUTH_RATE_WINDOW.total_seconds()))},
            )


def ensure_allowed_origin(request: Request) -> None:
    settings: Settings = request.app.state.settings
    origin = request.headers.get("origin")
    if origin is None:
        raise HTTPException(status_code=403, detail="Request origin is not allowed.")
    allowed = {candidate.rstrip("/") for candidate in settings.cors_origins}
    same_origin = f"{request.url.scheme}://{request.headers.get('host', '')}"
    allowed.add(same_origin.rstrip("/"))
    if origin.rstrip("/") not in allowed:
        raise HTTPException(status_code=403, detail="Request origin is not allowed.")


def get_current_principal(request: Request) -> Principal:
    settings: Settings = request.app.state.settings
    raw_token = request.cookies.get(settings.session_cookie_name)
    if not raw_token:
        raise HTTPException(status_code=401, detail="Authentication is required.")
    hashed_token = token_hash(raw_token)
    now = datetime.now(UTC).isoformat()
    row = request.app.state.database.get_session(hashed_token, now)
    if row is None:
        raise HTTPException(status_code=401, detail="Authentication is required.")
    return Principal(
        user_id=UUID(row["user_id"]),
        email=row["email"],
        tenant_id=UUID(row["tenant_id"]),
        tenant_role=row["tenant_role"],
        platform_role=row["platform_role"],
        session_id=UUID(row["session_id"]),
        session_token_hash=hashed_token,
        csrf_token_hash=row["csrf_token_hash"],
    )


def require_csrf(
    request: Request,
    principal: Annotated[Principal, Depends(get_current_principal)],
) -> Principal:
    ensure_allowed_origin(request)
    submitted = request.headers.get("x-csrf-token", "")
    if not submitted or not hmac.compare_digest(
        token_hash(submitted),
        principal.csrf_token_hash,
    ):
        raise HTTPException(status_code=403, detail="CSRF validation failed.")
    return principal


def require_platform_admin(
    principal: Annotated[Principal, Depends(require_csrf)],
) -> Principal:
    if principal.platform_role != "admin":
        raise HTTPException(status_code=403, detail="Administrator access is required.")
    return principal


def issue_session(
    database: Database,
    settings: Settings,
    user: dict[str, str],
) -> tuple[Principal, str, str]:
    raw_token = secrets.token_urlsafe(32)
    csrf_token = secrets.token_urlsafe(32)
    session_id = uuid4()
    now = datetime.now(UTC)
    database.create_session(
        session_id,
        token_hash(raw_token),
        token_hash(csrf_token),
        UUID(user["id"]),
        UUID(user["tenant_id"]),
        now.isoformat(),
        (now + timedelta(hours=settings.session_ttl_hours)).isoformat(),
    )
    principal = Principal(
        user_id=UUID(user["id"]),
        email=user["email"],
        tenant_id=UUID(user["tenant_id"]),
        tenant_role=user["tenant_role"],
        platform_role=user["platform_role"],
        session_id=session_id,
        session_token_hash=token_hash(raw_token),
        csrf_token_hash=token_hash(csrf_token),
    )
    return principal, raw_token, csrf_token


def user_response(principal: Principal) -> dict[str, str]:
    return {
        "id": str(principal.user_id),
        "email": principal.email,
        "platform_role": principal.platform_role,
        "tenant_id": str(principal.tenant_id),
        "tenant_role": principal.tenant_role,
    }


def set_session_cookie(request: Request, response: Response, raw_token: str) -> None:
    settings: Settings = request.app.state.settings
    response.headers["Cache-Control"] = "no-store"
    response.set_cookie(
        key=settings.session_cookie_name,
        value=raw_token,
        max_age=settings.session_ttl_hours * 3600,
        httponly=True,
        secure=settings.session_cookie_secure,
        samesite=settings.session_cookie_samesite,
        path="/",
    )


def clear_session_cookie(request: Request, response: Response) -> None:
    settings: Settings = request.app.state.settings
    response.headers["Cache-Control"] = "no-store"
    response.delete_cookie(
        key=settings.session_cookie_name,
        httponly=True,
        secure=settings.session_cookie_secure,
        samesite=settings.session_cookie_samesite,
        path="/",
    )


def rotate_csrf_token(
    database: Database,
    principal: Principal,
) -> str:
    csrf_token = secrets.token_urlsafe(32)
    database.update_session_csrf(principal.session_id, token_hash(csrf_token))
    return csrf_token


def verify_login_password(row, password: str) -> bool:
    stored_hash = row["password_hash"] if row is not None else _DUMMY_PASSWORD_HASH
    valid = verify_password(stored_hash, password)
    return row is not None and row["status"] == "active" and valid
