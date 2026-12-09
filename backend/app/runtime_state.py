import asyncio
import math
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from enum import StrEnum
from typing import Protocol
from uuid import UUID, uuid4

from app.providers.base import (
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderConnectionError,
    ProviderError,
    ProviderInvalidRequestError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderTransientError,
)


class RuntimeState(StrEnum):
    UNKNOWN = "unknown"
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


class _CircuitPhase(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class Clock(Protocol):
    def monotonic(self) -> float: ...

    def utcnow(self) -> datetime: ...


class _SystemClock:
    def monotonic(self) -> float:
        return time.monotonic()

    def utcnow(self) -> datetime:
        return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class RuntimeStateSnapshot:
    state: RuntimeState
    cooldown_until: datetime | None
    last_success_at: datetime | None
    last_failure_at: datetime | None
    last_error_category: str | None
    status_code: int | None
    consecutive_failures: int


@dataclass(frozen=True, slots=True)
class RecoveryLease:
    provider_id: str
    model_id: str | None
    token: UUID
    generation: int
    provider_generation: int
    provider_failure_generation: int = 0


@dataclass(frozen=True, slots=True)
class RuntimeAdmission:
    provider_id: str
    model_id: str
    provider_generation: int
    model_generation: int
    provider_failure_generation: int = 0
    model_failure_generation: int = 0


@dataclass
class _RuntimeEntry:
    state: RuntimeState = RuntimeState.UNKNOWN
    circuit_phase: _CircuitPhase = _CircuitPhase.CLOSED
    cooldown_until_monotonic: float | None = None
    recovery_allowed: bool = False
    lease_token: UUID | None = None
    last_success_at: datetime | None = None
    last_failure_at: datetime | None = None
    last_error_category: str | None = None
    status_code: int | None = None
    consecutive_failures: int = 0
    generation: int = 0
    failure_generation: int = 0


class ProviderRuntimeStateService:
    """Process-local provider and model state with atomic async transitions."""

    def __init__(self, clock: Clock | None = None) -> None:
        self._clock = clock or _SystemClock()
        self._lock = asyncio.Lock()
        self._providers: dict[str, _RuntimeEntry] = {}
        self._models: dict[tuple[str, str], _RuntimeEntry] = {}

    async def provider_snapshot(self, provider_id: str) -> RuntimeStateSnapshot:
        self._validate_id(provider_id, "provider_id")
        async with self._lock:
            entry = self._providers.setdefault(provider_id, _RuntimeEntry())
            return self._snapshot(entry)

    async def model_snapshot(
        self, provider_id: str, model_id: str
    ) -> RuntimeStateSnapshot:
        key = self._model_key(provider_id, model_id)
        async with self._lock:
            entry = self._models.setdefault(key, _RuntimeEntry())
            return self._snapshot(entry)

    async def record_success(
        self,
        provider_id: str,
        model_id: str,
        *,
        admission: RuntimeAdmission | None = None,
        recovery_leases: tuple[RecoveryLease, ...] = (),
    ) -> None:
        key = self._model_key(provider_id, model_id)
        async with self._lock:
            self._validate_recovery_leases(provider_id, model_id, recovery_leases)
            (
                provider_current,
                model_current,
                provider_failure_current,
                model_failure_current,
            ) = self._validate_admission(provider_id, model_id, admission)
            now = self._utc_now()
            provider = self._providers.setdefault(provider_id, _RuntimeEntry())
            provider_lease = any(lease.model_id is None for lease in recovery_leases)
            may_update_provider = (
                provider_current
                and provider_failure_current
                and (
                    provider.circuit_phase is not _CircuitPhase.HALF_OPEN
                    or provider_lease
                )
            )
            may_update_model = (
                model_current and model_failure_current and provider_failure_current
            )
            if not may_update_provider and not may_update_model:
                raise RuntimeError("The runtime admission is no longer current.")
            if may_update_provider:
                self._mark_success(provider, now)
            if may_update_model:
                self._mark_success(self._models.setdefault(key, _RuntimeEntry()), now)

    async def record_failure(
        self,
        provider_id: str,
        model_id: str,
        error: ProviderError,
        *,
        cooldown_seconds: float | None = None,
        admission: RuntimeAdmission | None = None,
        recovery_leases: tuple[RecoveryLease, ...] = (),
    ) -> None:
        key = self._model_key(provider_id, model_id)
        if not isinstance(error, ProviderError):
            raise TypeError("error must be a normalized ProviderError.")
        if cooldown_seconds is not None:
            cooldown_seconds = self._validate_duration(cooldown_seconds)
            if not isinstance(
                error,
                (
                    ProviderRateLimitError,
                    ProviderTimeoutError,
                    ProviderConnectionError,
                    ProviderTransientError,
                ),
            ):
                raise ValueError("cooldown_seconds requires a retryable provider error.")

        now = self._utc_now()
        retry_after = None
        if isinstance(error, ProviderRateLimitError) and error.retry_after is not None:
            retry_after = self._parse_retry_after(error.retry_after, now)
        duration = retry_after if retry_after is not None else cooldown_seconds
        if duration is not None:
            self._validate_datetime_deadline(now, duration)

        async with self._lock:
            self._validate_recovery_leases(provider_id, model_id, recovery_leases)
            provider_current, model_current, _, _ = self._validate_admission(
                provider_id, model_id, admission
            )
            provider = self._providers.setdefault(provider_id, _RuntimeEntry())
            model = self._models.setdefault(key, _RuntimeEntry())
            if isinstance(error, (ProviderAuthenticationError, ProviderConfigurationError)):
                if not provider_current:
                    raise RuntimeError("The runtime admission is no longer current.")
                self._invalidate_model_leases(provider_id)
                self._mark_failure(provider, error, RuntimeState.UNAVAILABLE, now)
                self._open_without_recovery(provider)
                self._release_leases(recovery_leases)
            elif isinstance(error, ProviderInvalidRequestError):
                if not model_current:
                    raise RuntimeError("The runtime admission is no longer current.")
                self._mark_failure(model, error, RuntimeState.UNAVAILABLE, now)
                self._open_without_recovery(model)
                if any(lease.model_id is None for lease in recovery_leases) and provider_current:
                    self._invalidate_model_leases(provider_id)
                    self._mark_success(provider, now)
                self._release_leases(recovery_leases)
            elif isinstance(error, ProviderRateLimitError):
                if not model_current:
                    raise RuntimeError("The runtime admission is no longer current.")
                self._mark_failure(model, error, RuntimeState.DEGRADED, now)
                if duration is not None and duration > 0:
                    self._set_cooldown(model, duration, now)
                if any(lease.model_id is None for lease in recovery_leases) and provider_current:
                    self._invalidate_model_leases(provider_id)
                    self._mark_success(provider, now)
                self._release_leases(recovery_leases)
            elif isinstance(
                error,
                (ProviderTimeoutError, ProviderConnectionError, ProviderTransientError),
            ):
                if not provider_current and not model_current:
                    raise RuntimeError("The runtime admission is no longer current.")
                if provider_current:
                    self._invalidate_model_leases(provider_id)
                    self._mark_failure(provider, error, RuntimeState.DEGRADED, now)
                if model_current:
                    self._mark_failure(model, error, RuntimeState.DEGRADED, now)
                if duration is not None and duration > 0:
                    if any(lease.model_id is None for lease in recovery_leases):
                        if provider_current:
                            self._set_cooldown(provider, duration, now)
                    elif model_current:
                        self._set_cooldown(model, duration, now)
                self._release_leases(recovery_leases)
            else:
                if not provider_current and not model_current:
                    raise RuntimeError("The runtime admission is no longer current.")
                if provider_current:
                    self._invalidate_model_leases(provider_id)
                    self._mark_failure(provider, error, RuntimeState.DEGRADED, now)
                if model_current:
                    self._mark_failure(model, error, RuntimeState.DEGRADED, now)
                self._release_leases(recovery_leases)

    async def capture_admission(
        self,
        provider_id: str,
        model_id: str,
        *,
        recovery_leases: tuple[RecoveryLease, ...] = (),
    ) -> RuntimeAdmission | None:
        key = self._model_key(provider_id, model_id)
        async with self._lock:
            provider = self._providers.setdefault(provider_id, _RuntimeEntry())
            model = self._models.setdefault(key, _RuntimeEntry())
            self._refresh_cooldown(provider)
            self._refresh_cooldown(model)
            if (
                provider.state is RuntimeState.UNAVAILABLE
                or model.state is RuntimeState.UNAVAILABLE
                or provider.cooldown_until_monotonic is not None
                or model.cooldown_until_monotonic is not None
            ):
                return None
            self._validate_recovery_leases(provider_id, model_id, recovery_leases)
            targets = (
                (provider_id, None, provider),
                (provider_id, model_id, model),
            )
            for target_provider_id, target_model_id, entry in targets:
                target_lease = next(
                    (
                        lease
                        for lease in recovery_leases
                        if lease.provider_id == target_provider_id
                        and lease.model_id == target_model_id
                    ),
                    None,
                )
                if (
                    entry.circuit_phase in (_CircuitPhase.OPEN, _CircuitPhase.HALF_OPEN)
                    and (not entry.recovery_allowed or target_lease is None)
                ):
                    return None
            return RuntimeAdmission(
                provider_id,
                model_id,
                provider.generation,
                model.generation,
                provider.failure_generation,
                model.failure_generation,
            )

    async def set_cooldown(
        self,
        provider_id: str,
        duration_seconds: float,
        *,
        model_id: str | None = None,
    ) -> RuntimeStateSnapshot:
        self._validate_id(provider_id, "provider_id")
        duration = self._validate_duration(duration_seconds)
        now = self._utc_now()
        self._validate_datetime_deadline(now, duration)
        async with self._lock:
            entry = self._target_entry(provider_id, model_id)
            if model_id is None:
                self._invalidate_model_leases(provider_id)
            self._set_cooldown(entry, duration, now)
            return self._snapshot(entry)

    async def acquire_recovery_lease(
        self,
        provider_id: str,
        *,
        model_id: str | None = None,
    ) -> RecoveryLease | None:
        self._validate_id(provider_id, "provider_id")
        if model_id is not None:
            self._validate_id(model_id, "model_id")
        async with self._lock:
            entry = self._target_entry(provider_id, model_id)
            self._refresh_cooldown(entry)
            if (
                entry.circuit_phase is not _CircuitPhase.OPEN
                or not entry.recovery_allowed
                or entry.cooldown_until_monotonic is not None
                or entry.lease_token is not None
            ):
                return None
            token = uuid4()
            entry.circuit_phase = _CircuitPhase.HALF_OPEN
            entry.lease_token = token
            provider = self._providers.setdefault(provider_id, _RuntimeEntry())
            return RecoveryLease(
                provider_id,
                model_id,
                token,
                entry.generation,
                provider.generation,
                provider.failure_generation,
            )

    async def recovery_required(
        self,
        provider_id: str,
        *,
        model_id: str | None = None,
    ) -> bool:
        self._validate_id(provider_id, "provider_id")
        if model_id is not None:
            self._validate_id(model_id, "model_id")
        async with self._lock:
            entry = self._target_entry(provider_id, model_id)
            self._refresh_cooldown(entry)
            return (
                entry.circuit_phase in (_CircuitPhase.OPEN, _CircuitPhase.HALF_OPEN)
                and entry.recovery_allowed
            )

    async def target_cooling_down(
        self,
        provider_id: str,
        *,
        model_id: str | None = None,
    ) -> bool:
        self._validate_id(provider_id, "provider_id")
        if model_id is not None:
            self._validate_id(model_id, "model_id")
        async with self._lock:
            entry = self._target_entry(provider_id, model_id)
            self._refresh_cooldown(entry)
            return entry.cooldown_until_monotonic is not None

    async def release_recovery_lease(self, lease: RecoveryLease) -> None:
        async with self._lock:
            entry = self._target_entry(lease.provider_id, lease.model_id)
            if not self._lease_is_active(lease, entry):
                return
            entry.circuit_phase = _CircuitPhase.OPEN
            entry.cooldown_until_monotonic = None
            entry.recovery_allowed = True
            entry.lease_token = None
            if entry.state is RuntimeState.UNAVAILABLE:
                entry.state = RuntimeState.DEGRADED
            entry.generation += 1

    async def complete_recovery(
        self,
        lease: RecoveryLease,
        *,
        error: ProviderError | None = None,
        cooldown_seconds: float | None = None,
    ) -> None:
        if error is not None and not isinstance(error, ProviderError):
            raise TypeError("error must be a normalized ProviderError.")
        if error is None:
            if cooldown_seconds is not None:
                raise ValueError("A successful recovery cannot set a cooldown.")
            duration = None
        else:
            try:
                if isinstance(error, ProviderRateLimitError) and error.retry_after is not None:
                    duration = self._parse_retry_after(error.retry_after, self._utc_now())
                elif cooldown_seconds is not None:
                    duration = self._validate_duration(cooldown_seconds)
                else:
                    raise ValueError("A failed recovery requires a valid cooldown duration.")
                self._validate_datetime_deadline(self._utc_now(), duration)
            except (TypeError, ValueError):
                await self._release_failed_recovery(lease, error)
                raise

        async with self._lock:
            entry = self._target_entry(lease.provider_id, lease.model_id)
            if not self._lease_is_active(lease, entry):
                raise RuntimeError("The recovery lease is no longer active.")
            if error is None:
                now = self._utc_now()
                self._mark_success(entry, now)
                if lease.model_id is not None:
                    provider = self._providers.setdefault(
                        lease.provider_id, _RuntimeEntry()
                    )
                    if (
                        provider.circuit_phase is _CircuitPhase.CLOSED
                        and provider.failure_generation
                        == lease.provider_failure_generation
                    ):
                        self._mark_success(provider, now)
                return

            now = self._utc_now()
            self._mark_failure(entry, error, RuntimeState.UNAVAILABLE, now)
            self._set_cooldown(entry, duration, now)

    async def _release_failed_recovery(
        self,
        lease: RecoveryLease,
        error: ProviderError,
    ) -> None:
        async with self._lock:
            entry = self._target_entry(lease.provider_id, lease.model_id)
            if self._lease_is_active(lease, entry):
                self._mark_failure(entry, error, RuntimeState.DEGRADED, self._utc_now())

    def _target_entry(self, provider_id: str, model_id: str | None) -> _RuntimeEntry:
        if model_id is None:
            return self._providers.setdefault(provider_id, _RuntimeEntry())
        key = self._model_key(provider_id, model_id)
        return self._models.setdefault(key, _RuntimeEntry())

    def _validate_recovery_leases(
        self,
        provider_id: str,
        model_id: str,
        leases: tuple[RecoveryLease, ...],
    ) -> None:
        for lease in leases:
            if lease.provider_id != provider_id or (
                lease.model_id is not None and lease.model_id != model_id
            ):
                raise ValueError("The recovery lease does not match the provider and model.")
            entry = self._target_entry(lease.provider_id, lease.model_id)
            provider = self._providers.setdefault(lease.provider_id, _RuntimeEntry())
            if (
                not self._lease_is_active(lease, entry)
                or (
                    lease.model_id is not None
                    and provider.failure_generation
                    != lease.provider_failure_generation
                )
            ):
                raise RuntimeError("The recovery lease is no longer active.")

    def _validate_admission(
        self,
        provider_id: str,
        model_id: str,
        admission: RuntimeAdmission | None,
    ) -> tuple[bool, bool, bool, bool]:
        if admission is None:
            return True, True, True, True
        if admission.provider_id != provider_id or admission.model_id != model_id:
            raise ValueError("The admission does not match the provider and model.")
        provider = self._providers.setdefault(provider_id, _RuntimeEntry())
        model = self._models.setdefault((provider_id, model_id), _RuntimeEntry())
        return (
            provider.generation == admission.provider_generation,
            model.generation == admission.model_generation,
            provider.failure_generation == admission.provider_failure_generation,
            model.failure_generation == admission.model_failure_generation,
        )

    def _lease_is_active(self, lease: RecoveryLease, entry: _RuntimeEntry) -> bool:
        provider = self._providers.setdefault(lease.provider_id, _RuntimeEntry())
        return (
            entry.circuit_phase is _CircuitPhase.HALF_OPEN
            and entry.lease_token == lease.token
            and entry.generation == lease.generation
            and (
                lease.model_id is not None
                or provider.generation == lease.provider_generation
            )
        )

    def _invalidate_model_leases(self, provider_id: str) -> None:
        for (entry_provider_id, _), entry in self._models.items():
            if (
                entry_provider_id == provider_id
                and entry.circuit_phase is _CircuitPhase.HALF_OPEN
            ):
                entry.circuit_phase = _CircuitPhase.OPEN
                entry.cooldown_until_monotonic = None
                entry.recovery_allowed = True
                entry.lease_token = None
                if entry.state is RuntimeState.UNAVAILABLE:
                    entry.state = RuntimeState.DEGRADED
                entry.generation += 1

    def _release_leases(self, leases: tuple[RecoveryLease, ...]) -> None:
        for lease in leases:
            entry = self._target_entry(lease.provider_id, lease.model_id)
            if self._lease_is_active(lease, entry):
                entry.circuit_phase = _CircuitPhase.OPEN
                entry.cooldown_until_monotonic = None
                entry.recovery_allowed = True
                entry.lease_token = None
                if entry.state is RuntimeState.UNAVAILABLE:
                    entry.state = RuntimeState.DEGRADED
                entry.generation += 1

    def _snapshot(self, entry: _RuntimeEntry) -> RuntimeStateSnapshot:
        self._refresh_cooldown(entry)
        cooldown_until = None
        if entry.cooldown_until_monotonic is not None:
            remaining = entry.cooldown_until_monotonic - self._clock.monotonic()
            if remaining > 0:
                cooldown_until = self._utc_now() + timedelta(seconds=remaining)
        return RuntimeStateSnapshot(
            state=entry.state,
            cooldown_until=cooldown_until,
            last_success_at=entry.last_success_at,
            last_failure_at=entry.last_failure_at,
            last_error_category=entry.last_error_category,
            status_code=entry.status_code,
            consecutive_failures=entry.consecutive_failures,
        )

    def _refresh_cooldown(self, entry: _RuntimeEntry) -> None:
        deadline = entry.cooldown_until_monotonic
        if deadline is not None and deadline <= self._clock.monotonic():
            entry.cooldown_until_monotonic = None
            if entry.recovery_allowed:
                entry.state = RuntimeState.DEGRADED
            entry.generation += 1

    def _set_cooldown(
        self,
        entry: _RuntimeEntry,
        duration_seconds: float,
        now: datetime,
    ) -> None:
        duration = self._validate_duration(duration_seconds)
        self._validate_datetime_deadline(now, duration)
        entry.state = RuntimeState.UNAVAILABLE
        entry.circuit_phase = _CircuitPhase.OPEN
        entry.cooldown_until_monotonic = self._clock.monotonic() + duration
        entry.recovery_allowed = True
        entry.lease_token = None
        entry.generation += 1
        entry.failure_generation += 1

    @staticmethod
    def _open_without_recovery(entry: _RuntimeEntry) -> None:
        entry.circuit_phase = _CircuitPhase.OPEN
        entry.cooldown_until_monotonic = None
        entry.recovery_allowed = False
        entry.lease_token = None
        entry.generation += 1

    @staticmethod
    def _mark_success(entry: _RuntimeEntry, now: datetime) -> None:
        entry.state = RuntimeState.HEALTHY
        entry.circuit_phase = _CircuitPhase.CLOSED
        entry.cooldown_until_monotonic = None
        entry.recovery_allowed = False
        entry.lease_token = None
        entry.last_success_at = now
        entry.last_error_category = None
        entry.status_code = None
        entry.consecutive_failures = 0
        entry.generation += 1

    @staticmethod
    def _mark_failure(
        entry: _RuntimeEntry,
        error: ProviderError,
        state: RuntimeState,
        now: datetime,
    ) -> None:
        if entry.circuit_phase is _CircuitPhase.HALF_OPEN:
            entry.circuit_phase = _CircuitPhase.OPEN
            entry.cooldown_until_monotonic = None
            entry.recovery_allowed = True
            entry.lease_token = None
        entry.state = state
        entry.last_failure_at = now
        entry.last_error_category = error.category
        entry.status_code = error.status_code
        entry.consecutive_failures += 1
        entry.generation += 1
        entry.failure_generation += 1

    def _utc_now(self) -> datetime:
        now = self._clock.utcnow()
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("The clock must return timezone-aware UTC timestamps.")
        return now.astimezone(UTC)

    @staticmethod
    def _validate_id(value: str, field: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string.")

    @classmethod
    def _model_key(cls, provider_id: str, model_id: str) -> tuple[str, str]:
        cls._validate_id(provider_id, "provider_id")
        cls._validate_id(model_id, "model_id")
        return provider_id, model_id

    @staticmethod
    def _validate_duration(value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("Cooldown duration must be numeric.")
        duration = float(value)
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("Cooldown duration must be a finite non-negative number.")
        return duration

    @classmethod
    def _parse_retry_after(cls, value: str, now: datetime) -> float:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Retry-After must be a supported non-negative duration or HTTP date.")
        value = value.strip()
        if re.fullmatch(r"[0-9]+", value):
            duration = cls._validate_duration(int(value))
        else:
            try:
                retry_at = parsedate_to_datetime(value)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(
                    "Retry-After must be a supported non-negative duration or HTTP date."
                ) from error
            if retry_at.tzinfo is None or retry_at.utcoffset() is None:
                raise ValueError("Retry-After HTTP dates must include a timezone.")
            duration = cls._validate_duration(
                (retry_at.astimezone(UTC) - now).total_seconds()
            )
        cls._validate_datetime_deadline(now, duration)
        return duration

    @staticmethod
    def _validate_datetime_deadline(now: datetime, duration: float) -> None:
        try:
            now + timedelta(seconds=duration)
        except OverflowError as error:
            raise ValueError("Cooldown duration exceeds the supported datetime range.") from error
