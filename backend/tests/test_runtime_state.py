import asyncio
import math
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta

import pytest

from app.providers.base import (
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderInvalidRequestError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderTransientError,
)
from app.runtime_state import (
    ProviderRuntimeStateService,
    RuntimeState,
)


class FakeClock:
    def __init__(self) -> None:
        self.monotonic_now = 100.0
        self.utc_now = datetime(2026, 1, 1, tzinfo=UTC)

    def monotonic(self) -> float:
        return self.monotonic_now

    def utcnow(self) -> datetime:
        return self.utc_now

    def advance(self, seconds: float) -> None:
        self.monotonic_now += seconds
        self.utc_now += timedelta(seconds=seconds)


def run(coroutine):
    return asyncio.run(coroutine)


def test_provider_and_model_snapshots_start_unknown() -> None:
    service = ProviderRuntimeStateService(FakeClock())

    provider = run(service.provider_snapshot("provider-a"))
    model = run(service.model_snapshot("provider-a", "model-a"))

    assert provider.state is RuntimeState.UNKNOWN
    assert model.state is RuntimeState.UNKNOWN
    assert provider.cooldown_until is None
    assert model.cooldown_until is None


@pytest.mark.parametrize(
    ("error", "provider_state", "model_state"),
    [
        (
            ProviderRateLimitError("safe", status_code=429),
            RuntimeState.UNKNOWN,
            RuntimeState.DEGRADED,
        ),
        (
            ProviderAuthenticationError("safe", status_code=401),
            RuntimeState.UNAVAILABLE,
            RuntimeState.UNKNOWN,
        ),
        (
            ProviderInvalidRequestError("safe", status_code=404),
            RuntimeState.UNKNOWN,
            RuntimeState.UNAVAILABLE,
        ),
        (
            ProviderTimeoutError("safe", status_code=408),
            RuntimeState.DEGRADED,
            RuntimeState.DEGRADED,
        ),
        (
            ProviderConnectionError("safe"),
            RuntimeState.DEGRADED,
            RuntimeState.DEGRADED,
        ),
        (
            ProviderTransientError("safe", status_code=503),
            RuntimeState.DEGRADED,
            RuntimeState.DEGRADED,
        ),
    ],
)
def test_failure_categories_update_their_expected_state_scope(
    error,
    provider_state,
    model_state,
) -> None:
    service = ProviderRuntimeStateService(FakeClock())

    run(service.record_failure("provider-a", "model-a", error))

    assert run(service.provider_snapshot("provider-a")).state is provider_state
    assert run(service.model_snapshot("provider-a", "model-a")).state is model_state
    assert run(service.model_snapshot("provider-a", "model-b")).state is RuntimeState.UNKNOWN


def test_success_marks_provider_and_model_healthy_and_clears_failure_counts() -> None:
    service = ProviderRuntimeStateService(FakeClock())
    run(
        service.record_failure(
            "provider-a",
            "model-a",
            ProviderTransientError("safe", status_code=503),
        )
    )

    run(service.record_success("provider-a", "model-a"))

    provider = run(service.provider_snapshot("provider-a"))
    model = run(service.model_snapshot("provider-a", "model-a"))
    assert provider.state is model.state is RuntimeState.HEALTHY
    assert provider.consecutive_failures == model.consecutive_failures == 0
    assert provider.last_success_at == model.last_success_at
    assert provider.last_success_at.tzinfo is UTC
    assert provider.last_error_category is model.last_error_category is None


def test_older_admission_success_cannot_clear_a_newer_rate_limit_cooldown() -> None:
    clock = FakeClock()
    service = ProviderRuntimeStateService(clock)

    async def concurrent_outcomes():
        admission_a = await service.capture_admission("provider-a", "model-a")
        admission_b = await service.capture_admission("provider-a", "model-a")
        assert admission_a is not None
        assert admission_b is not None

        await service.record_failure(
            "provider-a",
            "model-a",
            ProviderRateLimitError("safe", status_code=429, retry_after="30"),
            admission=admission_b,
        )
        await service.record_success(
            "provider-a",
            "model-a",
            admission=admission_a,
        )
        return await service.model_snapshot("provider-a", "model-a")

    model = run(concurrent_outcomes())

    assert model.state is RuntimeState.UNAVAILABLE
    assert model.cooldown_until == clock.utcnow() + timedelta(seconds=30)
    assert model.last_error_category == "rate_limited"


def test_older_admission_success_cannot_clear_newer_provider_failure() -> None:
    service = ProviderRuntimeStateService(FakeClock())

    async def concurrent_outcomes():
        old_success = await service.capture_admission("provider-a", "model-a")
        newer_failure = await service.capture_admission("provider-a", "model-b")
        assert old_success is not None
        assert newer_failure is not None

        await service.record_failure(
            "provider-a",
            "model-b",
            ProviderAuthenticationError("safe", status_code=401),
            admission=newer_failure,
        )
        with pytest.raises(RuntimeError, match="runtime admission"):
            await service.record_success(
                "provider-a",
                "model-a",
                admission=old_success,
            )
        return (
            await service.provider_snapshot("provider-a"),
            await service.model_snapshot("provider-a", "model-a"),
        )

    provider, model = run(concurrent_outcomes())

    assert provider.state is RuntimeState.UNAVAILABLE
    assert provider.last_error_category == "authentication"
    assert model.state is RuntimeState.UNKNOWN


def test_concurrent_successes_for_models_on_one_provider_update_both_models() -> None:
    service = ProviderRuntimeStateService(FakeClock())

    async def complete_concurrently():
        first_admission = await service.capture_admission("provider-a", "model-a")
        second_admission = await service.capture_admission("provider-a", "model-b")
        assert first_admission is not None
        assert second_admission is not None
        await asyncio.gather(
            service.record_success(
                "provider-a",
                "model-a",
                admission=first_admission,
            ),
            service.record_success(
                "provider-a",
                "model-b",
                admission=second_admission,
            ),
        )
        return (
            await service.provider_snapshot("provider-a"),
            await service.model_snapshot("provider-a", "model-a"),
            await service.model_snapshot("provider-a", "model-b"),
        )

    provider, first_model, second_model = run(complete_concurrently())

    assert provider.state is RuntimeState.HEALTHY
    assert first_model.state is second_model.state is RuntimeState.HEALTHY


def test_unrelated_model_success_does_not_invalidate_recovery_lease() -> None:
    clock = FakeClock()
    service = ProviderRuntimeStateService(clock)

    async def finish_independent_recoveries():
        await service.set_cooldown("provider-a", 5, model_id="model-a")
        clock.advance(5)
        recovery_lease = await service.acquire_recovery_lease(
            "provider-a",
            model_id="model-a",
        )
        other_model_admission = await service.capture_admission(
            "provider-a",
            "model-b",
        )
        assert recovery_lease is not None
        assert other_model_admission is not None

        await service.record_success(
            "provider-a",
            "model-b",
            admission=other_model_admission,
        )
        await service.complete_recovery(recovery_lease)
        return (
            await service.provider_snapshot("provider-a"),
            await service.model_snapshot("provider-a", "model-a"),
            await service.model_snapshot("provider-a", "model-b"),
        )

    provider, recovering_model, other_model = run(finish_independent_recoveries())

    assert provider.state is RuntimeState.HEALTHY
    assert recovering_model.state is RuntimeState.HEALTHY
    assert other_model.state is RuntimeState.HEALTHY


def test_model_failure_remains_independent_after_other_model_success() -> None:
    service = ProviderRuntimeStateService(FakeClock())

    async def record_independent_outcomes():
        first_admission = await service.capture_admission("provider-a", "model-a")
        second_admission = await service.capture_admission("provider-a", "model-b")
        assert first_admission is not None
        assert second_admission is not None
        await service.record_success(
            "provider-a",
            "model-a",
            admission=first_admission,
        )
        await service.record_failure(
            "provider-a",
            "model-b",
            ProviderTransientError("safe", status_code=503),
            admission=second_admission,
        )
        return (
            await service.provider_snapshot("provider-a"),
            await service.model_snapshot("provider-a", "model-b"),
        )

    provider, model = run(record_independent_outcomes())

    assert provider.state is RuntimeState.HEALTHY
    assert model.state is RuntimeState.DEGRADED
    assert model.last_error_category == "transient_server"


def test_model_keys_are_isolated_by_provider_id() -> None:
    service = ProviderRuntimeStateService(FakeClock())

    run(
        service.record_failure(
            "provider-a",
            "shared-model-id",
            ProviderInvalidRequestError("safe", status_code=404),
        )
    )

    assert (
        run(service.model_snapshot("provider-a", "shared-model-id")).state
        is RuntimeState.UNAVAILABLE
    )
    assert (
        run(service.model_snapshot("provider-b", "shared-model-id")).state
        is RuntimeState.UNKNOWN
    )
    assert run(service.provider_snapshot("provider-a")).state is RuntimeState.UNKNOWN
    assert run(service.provider_snapshot("provider-b")).state is RuntimeState.UNKNOWN


def test_rate_limit_cooldown_expires_using_monotonic_clock() -> None:
    clock = FakeClock()
    service = ProviderRuntimeStateService(clock)

    run(
        service.record_failure(
            "provider-a",
            "model-a",
            ProviderRateLimitError("safe", status_code=429, retry_after="10"),
        )
    )

    active = run(service.model_snapshot("provider-a", "model-a"))
    assert active.state is RuntimeState.UNAVAILABLE
    assert active.cooldown_until == clock.utcnow() + timedelta(seconds=10)
    assert run(service.provider_snapshot("provider-a")).state is RuntimeState.UNKNOWN
    assert run(
        service.acquire_recovery_lease("provider-a", model_id="model-a")
    ) is None

    clock.advance(9)
    assert run(service.model_snapshot("provider-a", "model-a")).state is RuntimeState.UNAVAILABLE
    clock.advance(1)
    expired = run(service.model_snapshot("provider-a", "model-a"))
    assert expired.state is RuntimeState.DEGRADED
    assert expired.cooldown_until is None
    assert run(
        service.acquire_recovery_lease("provider-a", model_id="model-a")
    ) is not None


@pytest.mark.parametrize("retry_after", ["-1", "NaN", "inf", "-inf", "not-a-date"])
def test_invalid_retry_after_values_are_rejected_without_state_change(retry_after) -> None:
    service = ProviderRuntimeStateService(FakeClock())

    with pytest.raises(ValueError, match="Retry-After"):
        run(
            service.record_failure(
                "provider-a",
                "model-a",
                ProviderRateLimitError(
                    "safe",
                    status_code=429,
                    retry_after=retry_after,
                ),
            )
        )

    assert run(service.model_snapshot("provider-a", "model-a")).state is RuntimeState.UNKNOWN
    assert run(service.provider_snapshot("provider-a")).state is RuntimeState.UNKNOWN


@pytest.mark.parametrize("duration", [-1, math.nan, math.inf, -math.inf])
def test_invalid_cooldown_durations_are_rejected(duration) -> None:
    service = ProviderRuntimeStateService(FakeClock())

    with pytest.raises(ValueError, match="Cooldown duration"):
        run(service.set_cooldown("provider-a", duration, model_id="model-a"))


def test_non_numeric_cooldown_duration_is_rejected() -> None:
    service = ProviderRuntimeStateService(FakeClock())

    with pytest.raises(TypeError, match="Cooldown duration"):
        run(service.set_cooldown("provider-a", True, model_id="model-a"))


def test_only_one_concurrent_attempt_receives_half_open_lease() -> None:
    clock = FakeClock()
    service = ProviderRuntimeStateService(clock)

    async def acquire_after_cooldown():
        await service.set_cooldown("provider-a", 5, model_id="model-a")
        clock.advance(5)
        return await asyncio.gather(
            *(
                service.acquire_recovery_lease("provider-a", model_id="model-a")
                for _ in range(20)
            )
        )

    leases = run(acquire_after_cooldown())

    assert sum(lease is not None for lease in leases) == 1


def test_new_failure_invalidates_lease_and_stale_completion_preserves_state() -> None:
    clock = FakeClock()
    service = ProviderRuntimeStateService(clock)

    async def fail_during_recovery():
        await service.set_cooldown("provider-a", 5, model_id="model-a")
        clock.advance(5)
        lease = await service.acquire_recovery_lease(
            "provider-a", model_id="model-a"
        )
        assert lease is not None
        await service.record_failure(
            "provider-a",
            "model-a",
            ProviderTimeoutError("safe", status_code=408),
        )
        provider_before = await service.provider_snapshot("provider-a")
        model_before = await service.model_snapshot("provider-a", "model-a")

        with pytest.raises(RuntimeError, match="no longer active"):
            await service.complete_recovery(lease)

        return (
            provider_before,
            model_before,
            await service.provider_snapshot("provider-a"),
            await service.model_snapshot("provider-a", "model-a"),
        )

    provider_before, model_before, provider_after, model_after = run(
        fail_during_recovery()
    )

    assert provider_before == provider_after
    assert model_before == model_after
    assert model_after.state is RuntimeState.DEGRADED
    assert model_after.last_error_category == "timeout"


def test_older_model_lease_does_not_invalidate_newer_provider_lease() -> None:
    clock = FakeClock()
    service = ProviderRuntimeStateService(clock)

    async def complete_independent_leases():
        await service.set_cooldown("provider-a", 5)
        await service.set_cooldown("provider-a", 5, model_id="model-a")
        clock.advance(5)
        model_lease = await service.acquire_recovery_lease(
            "provider-a", model_id="model-a"
        )
        provider_lease = await service.acquire_recovery_lease("provider-a")
        assert model_lease is not None
        assert provider_lease is not None

        await service.complete_recovery(model_lease)
        await service.complete_recovery(provider_lease)

        return (
            await service.model_snapshot("provider-a", "model-a"),
            await service.provider_snapshot("provider-a"),
        )

    model, provider = run(complete_independent_leases())

    assert model.state is RuntimeState.HEALTHY
    assert provider.state is RuntimeState.HEALTHY


@pytest.mark.parametrize(
    "retry_after",
    ["malformed", "-1", "NaN", "inf", "-inf"],
)
def test_invalid_retry_after_during_recovery_releases_lease(retry_after) -> None:
    clock = FakeClock()
    service = ProviderRuntimeStateService(clock)

    async def recover_with_invalid_retry_after():
        await service.set_cooldown("provider-a", 5, model_id="model-a")
        clock.advance(5)
        lease = await service.acquire_recovery_lease(
            "provider-a", model_id="model-a"
        )
        assert lease is not None

        with pytest.raises(ValueError, match="Retry-After"):
            await service.complete_recovery(
                lease,
                error=ProviderRateLimitError(
                    "safe",
                    status_code=429,
                    retry_after=retry_after,
                ),
            )

        released = await service.model_snapshot("provider-a", "model-a")
        replacement_lease = await service.acquire_recovery_lease(
            "provider-a", model_id="model-a"
        )
        blocked = await service.acquire_recovery_lease(
            "provider-a", model_id="model-a"
        )
        assert replacement_lease is not None
        assert blocked is None
        await service.complete_recovery(replacement_lease)
        return released, await service.model_snapshot("provider-a", "model-a")

    released, recovered = run(recover_with_invalid_retry_after())

    assert released.state is RuntimeState.DEGRADED
    assert released.cooldown_until is None
    assert released.last_error_category == "rate_limited"
    assert recovered.state is RuntimeState.HEALTHY


def test_half_open_failure_reopens_and_successful_recovery_closes_circuit() -> None:
    clock = FakeClock()
    service = ProviderRuntimeStateService(clock)

    async def recover():
        await service.set_cooldown("provider-a", 5)
        clock.advance(5)
        failed_lease = await service.acquire_recovery_lease("provider-a")
        assert failed_lease is not None
        await service.complete_recovery(
            failed_lease,
            error=ProviderTransientError("safe", status_code=503),
            cooldown_seconds=3,
        )
        reopened = await service.provider_snapshot("provider-a")
        expected_reopen_deadline = clock.utcnow() + timedelta(seconds=3)
        blocked = await service.acquire_recovery_lease("provider-a")

        clock.advance(3)
        next_lease = await service.acquire_recovery_lease("provider-a")
        assert next_lease is not None
        await service.complete_recovery(next_lease)
        with pytest.raises(RuntimeError, match="no longer active"):
            await service.complete_recovery(next_lease)
        closed = await service.provider_snapshot("provider-a")
        no_longer_open = await service.acquire_recovery_lease("provider-a")
        return reopened, expected_reopen_deadline, blocked, closed, no_longer_open

    reopened, expected_deadline, blocked, closed, no_longer_open = run(recover())

    assert reopened.state is RuntimeState.UNAVAILABLE
    assert reopened.cooldown_until == expected_deadline
    assert blocked is None
    assert closed.state is RuntimeState.HEALTHY
    assert closed.cooldown_until is None
    assert no_longer_open is None


def test_snapshots_are_immutable_and_detached_from_internal_state() -> None:
    service = ProviderRuntimeStateService(FakeClock())
    original = run(service.provider_snapshot("provider-a"))

    with pytest.raises(FrozenInstanceError):
        original.state = RuntimeState.HEALTHY

    run(service.record_success("provider-a", "model-a"))

    assert original.state is RuntimeState.UNKNOWN
    assert run(service.provider_snapshot("provider-a")).state is RuntimeState.HEALTHY
