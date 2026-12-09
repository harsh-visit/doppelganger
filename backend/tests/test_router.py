import asyncio
import logging
import time
from datetime import UTC, datetime, timedelta

import pytest

from app.config import ModelConfig, ProviderConfig
from app.instrumentation import (
    AttemptOutcome,
    ProviderAttemptEvent,
    create_request_context,
    flush_instrumentation_logs,
)
from app.providers.base import (
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderInvalidRequestError,
    ProviderRateLimitError,
    ProviderReply,
    ProviderTimeoutError,
    ProviderTransientError,
    ProviderUsage,
    UsageSource,
)
from app.providers.registry import ProviderAdapterRegistry
from app.registry import ModelRegistry
from app.router import (
    AllProvidersFailedError,
    ModelRouter,
    NoEligibleModelError,
    ProviderCapacityExceededError,
    RequestDeadlineExceededError,
    RetryPolicy,
    RouterShuttingDownError,
)
from app.runtime_state import ProviderRuntimeStateService, RuntimeState


class FakeClock:
    def __init__(self) -> None:
        self.now = 10.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def utcnow(self) -> datetime:
        return datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=self.now - 10)

    async def sleep(self, duration: float) -> None:
        self.sleeps.append(duration)
        self.now += duration


class StubAdapter:
    async def complete(self, provider, model, messages):
        return ProviderReply("unused")

    async def check_health(self, provider, model):
        return None


class FakeProvider:
    def __init__(self, complete) -> None:
        self._complete = complete
        self.calls: list[str] = []

    async def complete(self, model, messages):
        self.calls.append(model.id)
        return await self._complete(model, messages)

    async def check_health(self, model):
        return None


class RecordingInstrumentation:
    def __init__(self) -> None:
        self.requests = []
        self.attempts: list[ProviderAttemptEvent] = []

    def record_request(self, event) -> None:
        self.requests.append(event)

    def record_attempt(self, event: ProviderAttemptEvent) -> None:
        self.attempts.append(event)


def make_model(model_id: str, provider_id: str = "provider") -> ModelConfig:
    return ModelConfig(
        id=model_id,
        name=model_id,
        provider_id=provider_id,
        provider_model_id=model_id,
        context_length=4096,
    )


def make_router(
    models: list[ModelConfig],
    fake_provider: FakeProvider,
    *,
    policy: RetryPolicy | None = None,
    clock: FakeClock | None = None,
    runtime: ProviderRuntimeStateService | None = None,
    sleep=None,
    disabled_provider_ids: set[str] | None = None,
    instrumentation_recorder=None,
) -> ModelRouter:
    provider_ids = {model.provider_id for model in models}
    providers = ProviderAdapterRegistry(
        [
            ProviderConfig(
                id=provider_id,
                adapter_type="stub",
                enabled=provider_id not in (disabled_provider_ids or set()),
            )
            for provider_id in provider_ids
        ],
        {"stub": StubAdapter()},
    )
    registry = ModelRegistry(models, providers)
    if clock is not None:
        runtime = runtime or ProviderRuntimeStateService(clock)
    router = ModelRouter(
        registry,
        fake_provider,
        runtime,
        retry_policy=policy,
        instrumentation_recorder=instrumentation_recorder,
        monotonic=clock.monotonic if clock else time.monotonic,
        sleep=sleep or (clock.sleep if clock else asyncio.sleep),
        random_value=lambda: 0.5,
    )
    return router


async def return_reply(model, messages):
    return ProviderReply(f"response from {model.id}")


def test_success_updates_provider_and_model_runtime_state() -> None:
    model = make_model("provider/model")
    provider = FakeProvider(return_reply)
    router = make_router([model], provider)

    routed = asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    state = asyncio.run(router.runtime_state.provider_snapshot("provider"))
    model_state = asyncio.run(router.runtime_state.model_snapshot("provider", model.id))
    assert routed.reply.content == "response from provider/model"
    assert state.state is model_state.state is RuntimeState.HEALTHY


def test_primary_failure_is_recorded_before_fallback_attempt() -> None:
    primary = make_model("primary")
    backup = make_model("backup")
    clock = FakeClock()
    runtime = ProviderRuntimeStateService(clock)
    observed_states: list[RuntimeState] = []

    async def fail_primary(model, messages):
        if model.id == "primary":
            raise ProviderInvalidRequestError("safe", status_code=400)
        observed_states.append(
            (await runtime.model_snapshot("provider", "primary")).state
        )
        return ProviderReply("backup")

    provider = FakeProvider(fail_primary)
    router = make_router([primary, backup], provider, clock=clock, runtime=runtime)

    routed = asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    assert observed_states == [RuntimeState.UNAVAILABLE]
    assert routed.model.id == "backup"
    assert routed.fallback_used is True


def test_active_model_cooldown_skips_explicit_model_with_explanation() -> None:
    selected = make_model("selected")
    backup = make_model("backup")
    clock = FakeClock()
    runtime = ProviderRuntimeStateService(clock)
    asyncio.run(runtime.set_cooldown("provider", 30, model_id="selected"))
    provider = FakeProvider(return_reply)
    router = make_router([selected, backup], provider, clock=clock, runtime=runtime)

    routed = asyncio.run(
        router.complete([{"role": "user", "content": "hello"}], "selected")
    )

    assert provider.calls == ["backup"]
    assert routed.model.id == "backup"
    assert routed.fallback_used is True
    assert routed.route_reason == (
        "The selected model was cooling down. An eligible fallback was used."
    )


def test_provider_unavailability_excludes_its_models_only() -> None:
    failed_a = make_model("a/one", "provider-a")
    failed_b = make_model("a/two", "provider-a")
    healthy = make_model("b/model", "provider-b")
    runtime = ProviderRuntimeStateService()
    asyncio.run(
        runtime.record_failure(
            "provider-a",
            failed_a.id,
            ProviderAuthenticationError("safe", status_code=401),
        )
    )
    provider = FakeProvider(return_reply)
    router = make_router([failed_a, failed_b, healthy], provider, runtime=runtime)

    routed = asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    assert provider.calls == ["b/model"]
    assert routed.model.id == healthy.id
    assert (
        asyncio.run(runtime.model_snapshot("provider-a", failed_b.id)).state
        is RuntimeState.UNKNOWN
    )


def test_explicit_eligible_model_is_prioritized_over_registry_order() -> None:
    first = make_model("first")
    selected = make_model("selected")
    provider = FakeProvider(return_reply)
    router = make_router([first, selected], provider)

    routed = asyncio.run(
        router.complete([{"role": "user", "content": "hello"}], "selected")
    )

    assert provider.calls == ["selected"]
    assert routed.model.id == "selected"
    assert routed.fallback_used is False
    assert routed.route_reason is None


def test_unconfigured_registry_entry_does_not_make_first_eligible_a_fallback() -> None:
    unconfigured = make_model("unconfigured", "disabled-provider")
    eligible = make_model("eligible", "enabled-provider")
    provider = FakeProvider(return_reply)
    router = make_router(
        [unconfigured, eligible],
        provider,
        disabled_provider_ids={"disabled-provider"},
    )

    routed = asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    assert provider.calls == ["eligible"]
    assert routed.model.id == "eligible"
    assert routed.fallback_used is False
    assert routed.route_reason is None


def test_rate_limit_cools_model_without_immediate_retry() -> None:
    primary = make_model("primary")
    backup = make_model("backup")
    clock = FakeClock()

    async def fail_with_rate_limit(model, messages):
        if model.id == "primary":
            raise ProviderRateLimitError("safe", status_code=429, retry_after="12")
        return ProviderReply("backup")

    provider = FakeProvider(fail_with_rate_limit)
    router = make_router(
        [primary, backup],
        provider,
        clock=clock,
        policy=RetryPolicy(rate_limit_cooldown_seconds=20),
    )

    routed = asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    assert provider.calls == ["primary", "backup"]
    assert routed.model.id == "backup"
    primary_state = asyncio.run(
        router.runtime_state.model_snapshot("provider", "primary")
    )
    assert primary_state.cooldown_until == clock.utcnow() + timedelta(seconds=12)
    assert clock.sleeps == []


def test_invalid_retry_after_uses_safe_configured_rate_limit_cooldown() -> None:
    primary = make_model("primary")
    backup = make_model("backup")
    clock = FakeClock()

    async def fail_with_malformed_rate_limit(model, messages):
        if model.id == "primary":
            raise ProviderRateLimitError("safe", status_code=429, retry_after="NaN")
        return ProviderReply("backup")

    provider = FakeProvider(fail_with_malformed_rate_limit)
    router = make_router(
        [primary, backup],
        provider,
        clock=clock,
        policy=RetryPolicy(rate_limit_cooldown_seconds=20),
    )

    routed = asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    assert routed.model.id == "backup"
    assert clock.sleeps == []
    primary_state = asyncio.run(
        router.runtime_state.model_snapshot("provider", "primary")
    )
    assert primary_state.cooldown_until == clock.utcnow() + timedelta(seconds=20)


@pytest.mark.parametrize(
    "error",
    [
        ProviderAuthenticationError("safe", status_code=401),
        ProviderInvalidRequestError("safe", status_code=400),
    ],
)
def test_authentication_and_invalid_request_are_not_retried(error) -> None:
    primary = make_model("primary", "provider-a")
    backup = make_model("backup", "provider-b")

    async def fail_primary(model, messages):
        if model.id == "primary":
            raise error
        return ProviderReply("backup")

    provider = FakeProvider(fail_primary)
    router = make_router(
        [primary, backup],
        provider,
        policy=RetryPolicy(max_retries_per_target=3),
    )

    routed = asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    assert provider.calls == ["primary", "backup"]
    assert routed.model.id == "backup"


@pytest.mark.parametrize(
    "transient_error",
    [ProviderTimeoutError, ProviderConnectionError, ProviderTransientError],
)
def test_transient_failure_retries_within_target_limit(transient_error) -> None:
    model = make_model("provider/model")
    clock = FakeClock()
    count = 0

    async def fail_once(target, messages):
        nonlocal count
        count += 1
        if count == 1:
            raise transient_error("safe", status_code=503)
        return ProviderReply("recovered")

    provider = FakeProvider(fail_once)
    router = make_router(
        [model],
        provider,
        clock=clock,
        policy=RetryPolicy(
            max_retries_per_target=1,
            max_total_attempts=3,
            backoff_base_seconds=0.2,
            backoff_jitter_seconds=0.2,
        ),
    )

    routed = asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    assert provider.calls == ["provider/model", "provider/model"]
    assert clock.sleeps == pytest.approx([0.3])
    assert routed.reply.content == "recovered"
    assert (
        asyncio.run(router.runtime_state.model_snapshot("provider", model.id)).state
        is RuntimeState.HEALTHY
    )


def test_concurrent_transient_failures_share_a_single_retry_slot() -> None:
    model = make_model("provider/model")
    clock = FakeClock()
    initial_calls = 0
    both_started = asyncio.Event()

    async def fail_concurrent_initial_calls(target, messages):
        nonlocal initial_calls
        if initial_calls < 2:
            initial_calls += 1
            if initial_calls == 2:
                both_started.set()
            await both_started.wait()
            raise ProviderConnectionError("safe")
        return ProviderReply("retry succeeded")

    async def yielding_fake_sleep(duration):
        await clock.sleep(duration)
        await asyncio.sleep(0)

    provider = FakeProvider(fail_concurrent_initial_calls)
    router = make_router(
        [model],
        provider,
        clock=clock,
        policy=RetryPolicy(
            max_retries_per_target=1,
            max_total_attempts=4,
            transient_cooldown_seconds=1,
        ),
        sleep=yielding_fake_sleep,
    )

    async def run_concurrently():
        return await asyncio.gather(
            router.complete([{"role": "user", "content": "first"}]),
            router.complete([{"role": "user", "content": "second"}]),
            return_exceptions=True,
        )

    results = asyncio.run(run_concurrently())

    assert provider.calls.count("provider/model") == 3
    assert sum(not isinstance(result, Exception) for result in results) == 1
    assert sum(isinstance(result, AllProvidersFailedError) for result in results) == 1


def test_total_attempt_limit_caps_calls_across_candidates() -> None:
    models = [make_model("one"), make_model("two"), make_model("three")]

    async def always_fail(model, messages):
        raise ProviderConnectionError("safe")

    provider = FakeProvider(always_fail)
    router = make_router(
        models,
        provider,
        policy=RetryPolicy(max_retries_per_target=2, max_total_attempts=2),
    )

    with pytest.raises(AllProvidersFailedError):
        asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    assert len(provider.calls) == 2


def test_backoff_wait_is_bounded_by_total_request_deadline() -> None:
    model = make_model("provider/model")
    clock = FakeClock()

    async def always_fail(target, messages):
        raise ProviderTimeoutError("safe")

    provider = FakeProvider(always_fail)
    router = make_router(
        [model],
        provider,
        clock=clock,
        policy=RetryPolicy(
            max_retries_per_target=3,
            max_total_attempts=5,
            request_timeout_seconds=0.4,
            backoff_base_seconds=1,
            backoff_max_seconds=2,
            backoff_jitter_seconds=0,
        ),
    )

    with pytest.raises(RequestDeadlineExceededError):
        asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    assert provider.calls == ["provider/model"]
    state = asyncio.run(router.runtime_state.model_snapshot("provider", model.id))
    assert state.last_error_category == "timeout"
    assert clock.sleeps == pytest.approx([0.4])
    state = asyncio.run(router.runtime_state.model_snapshot("provider", model.id))
    assert state.state is RuntimeState.UNAVAILABLE


def test_deadline_exhaustion_during_admission_does_not_start_provider_call() -> None:
    model = make_model("provider/model")
    clock = FakeClock()
    provider = FakeProvider(return_reply)
    router = make_router(
        [model],
        provider,
        clock=clock,
        policy=RetryPolicy(request_timeout_seconds=1),
    )
    original_snapshot = router.runtime_state.provider_snapshot

    async def expire_during_admission(provider_id):
        clock.now += 1
        return await original_snapshot(provider_id)

    router.runtime_state.provider_snapshot = expire_during_admission

    with pytest.raises(RequestDeadlineExceededError):
        asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    assert provider.calls == []


def test_deadline_after_provider_lease_acquisition_releases_partial_lease() -> None:
    model = make_model("provider/model")
    clock = FakeClock()
    runtime = ProviderRuntimeStateService(clock)
    asyncio.run(runtime.set_cooldown("provider", 1))
    clock.now += 1
    provider = FakeProvider(return_reply)
    router = make_router(
        [model],
        provider,
        clock=clock,
        runtime=runtime,
        policy=RetryPolicy(request_timeout_seconds=1),
    )
    original_acquire = runtime.acquire_recovery_lease

    async def acquire_then_expire(provider_id, *, model_id=None):
        lease = await original_acquire(provider_id, model_id=model_id)
        if model_id is None:
            clock.now += 1
        return lease

    runtime.acquire_recovery_lease = acquire_then_expire

    with pytest.raises(RequestDeadlineExceededError):
        asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    replacement = asyncio.run(original_acquire("provider"))
    assert provider.calls == []
    assert replacement is not None


def test_deadline_exhaustion_during_provider_call_is_router_timeout() -> None:
    model = make_model("provider/model")
    clock = FakeClock()

    async def complete_past_deadline(target, messages):
        clock.now += 1
        return ProviderReply("late response")

    provider = FakeProvider(complete_past_deadline)
    router = make_router(
        [model],
        provider,
        clock=clock,
        policy=RetryPolicy(request_timeout_seconds=1),
    )

    with pytest.raises(RequestDeadlineExceededError):
        asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    assert provider.calls == ["provider/model"]


def test_provider_raised_timeout_error_is_not_normalized_or_retried() -> None:
    model = make_model("provider/model")

    async def raise_raw_timeout(target, messages):
        raise TimeoutError("raw adapter timeout")

    provider = FakeProvider(raise_raw_timeout)
    router = make_router(
        [model],
        provider,
        policy=RetryPolicy(max_retries_per_target=3, max_total_attempts=4),
    )

    with pytest.raises(TimeoutError, match="raw adapter timeout"):
        asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    assert provider.calls == ["provider/model"]
    state = asyncio.run(router.runtime_state.model_snapshot("provider", model.id))
    assert state.state is RuntimeState.UNKNOWN


def test_cancellation_resistant_provider_task_is_tracked_and_observed(caplog) -> None:
    model = make_model("provider/model")
    cancellation_seen = asyncio.Event()
    release_provider = asyncio.Event()
    provider_finished = asyncio.Event()

    async def suppress_cancellation(target, messages):
        try:
            await release_provider.wait()
        except asyncio.CancelledError:
            cancellation_seen.set()
            await release_provider.wait()
            raise RuntimeError("late provider failure")
        finally:
            provider_finished.set()

    provider = FakeProvider(suppress_cancellation)
    router = make_router(
        [model],
        provider,
        policy=RetryPolicy(
            max_retries_per_target=0,
            request_timeout_seconds=0.01,
        ),
    )

    async def run_with_resistant_provider():
        with pytest.raises(RequestDeadlineExceededError):
            await router.complete([{"role": "user", "content": "hello"}])
        await cancellation_seen.wait()
        assert len(router._provider_tasks) == 1
        release_provider.set()
        await provider_finished.wait()
        await asyncio.sleep(0)

    with caplog.at_level(logging.WARNING, logger="app.router"):
        asyncio.run(run_with_resistant_provider())
        assert flush_instrumentation_logs(2.0)

    assert not router._provider_tasks
    assert not router._abandoned_provider_tasks
    assert "Cancelled provider task completed with an error" in caplog.text


def test_shutdown_cancels_and_observes_normal_provider_task() -> None:
    model = make_model("provider/model")
    provider_started = asyncio.Event()

    async def wait_for_cancellation(target, messages):
        provider_started.set()
        await asyncio.Event().wait()

    router = make_router([model], FakeProvider(wait_for_cancellation))

    async def shutdown_router():
        request = asyncio.create_task(
            router.complete([{"role": "user", "content": "hello"}])
        )
        await provider_started.wait()
        await router.shutdown()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert not router._provider_tasks
        with pytest.raises(RouterShuttingDownError):
            await router.complete([{"role": "user", "content": "again"}])

    asyncio.run(shutdown_router())


def test_shutdown_bounds_wait_for_cancellation_resistant_provider(
    monkeypatch,
    caplog,
) -> None:
    monkeypatch.setattr("app.router.PROVIDER_SHUTDOWN_GRACE_SECONDS", 0.02)
    model = make_model("provider/model")
    cancellation_seen = asyncio.Event()
    release_provider = asyncio.Event()
    provider_finished = asyncio.Event()

    async def suppress_cancellation(target, messages):
        try:
            await release_provider.wait()
        except asyncio.CancelledError:
            cancellation_seen.set()
            while not release_provider.is_set():
                try:
                    await release_provider.wait()
                except asyncio.CancelledError:
                    continue
        finally:
            provider_finished.set()
        return ProviderReply("late response")

    router = make_router(
        [model],
        FakeProvider(suppress_cancellation),
        policy=RetryPolicy(
            max_retries_per_target=0,
            request_timeout_seconds=0.01,
        ),
    )

    async def shutdown_with_stuck_task():
        with pytest.raises(RequestDeadlineExceededError):
            await router.complete([{"role": "user", "content": "hello"}])
        await cancellation_seen.wait()
        started = time.monotonic()
        await router.shutdown()
        assert time.monotonic() - started < 0.15
        assert len(router._provider_tasks) == 1
        release_provider.set()
        await provider_finished.wait()
        await asyncio.sleep(0)
        assert not router._provider_tasks
        assert not router._abandoned_provider_tasks

    with caplog.at_level(logging.WARNING, logger="app.router"):
        asyncio.run(shutdown_with_stuck_task())
        assert flush_instrumentation_logs(2.0)

    assert "Router shutdown grace elapsed" in caplog.text


def test_provider_task_capacity_fails_fast_and_recovers_when_task_finishes(
    monkeypatch,
) -> None:
    monkeypatch.setattr("app.router.MAX_PROVIDER_TASKS", 1)
    first = make_model("model-a")
    second = make_model("model-b")
    provider_started = asyncio.Event()
    cancellation_seen = asyncio.Event()
    release_provider = asyncio.Event()
    provider_finished = asyncio.Event()
    call_count = 0

    async def suppress_first_cancellation(target, messages):
        nonlocal call_count
        call_count += 1
        if call_count > 1:
            return ProviderReply(f"response from {target.id}")
        provider_started.set()
        try:
            await release_provider.wait()
        except asyncio.CancelledError:
            cancellation_seen.set()
            while not release_provider.is_set():
                try:
                    await release_provider.wait()
                except asyncio.CancelledError:
                    continue
        finally:
            provider_finished.set()
        return ProviderReply("late response")

    provider = FakeProvider(suppress_first_cancellation)
    router = make_router(
        [first, second],
        provider,
        policy=RetryPolicy(
            max_retries_per_target=0,
            request_timeout_seconds=0.01,
        ),
    )

    async def exhaust_then_recover():
        with pytest.raises(RequestDeadlineExceededError):
            await router.complete(
                [{"role": "user", "content": "first"}],
                first.id,
            )
        await provider_started.wait()
        await cancellation_seen.wait()
        with pytest.raises(ProviderCapacityExceededError, match="saturated"):
            await router.complete(
                [{"role": "user", "content": "second"}],
                second.id,
            )
        assert provider.calls == [first.id]

        release_provider.set()
        await provider_finished.wait()
        await asyncio.sleep(0)
        routed = await router.complete(
            [{"role": "user", "content": "second"}],
            second.id,
        )
        assert routed.model.id == second.id
        assert provider.calls == [first.id, second.id]

    asyncio.run(exhaust_then_recover())


def test_delayed_failure_recording_respects_cleanup_allowance(monkeypatch) -> None:
    monkeypatch.setattr("app.router.REQUEST_CLEANUP_ALLOWANCE_SECONDS", 0.02)
    model = make_model("provider/model")
    clock = FakeClock()
    failure_recording_started = asyncio.Event()
    runtime = ProviderRuntimeStateService(clock)

    async def complete_past_deadline(target, messages):
        clock.now += 1
        return ProviderReply("late response")

    async def delay_failure_recording(*args, **kwargs):
        failure_recording_started.set()
        await asyncio.Event().wait()

    runtime.record_failure = delay_failure_recording
    router = make_router(
        [model],
        FakeProvider(complete_past_deadline),
        clock=clock,
        runtime=runtime,
        policy=RetryPolicy(request_timeout_seconds=1),
    )

    async def run_with_delayed_state():
        started = time.monotonic()
        with pytest.raises(RequestDeadlineExceededError):
            await router.complete([{"role": "user", "content": "hello"}])
        elapsed = time.monotonic() - started
        assert failure_recording_started.is_set()
        assert elapsed < 0.15

    asyncio.run(run_with_delayed_state())


def test_delayed_complete_lease_cleanup_is_bounded_and_eventually_releases(
    monkeypatch,
) -> None:
    monkeypatch.setattr("app.router.REQUEST_CLEANUP_ALLOWANCE_SECONDS", 0.02)
    model = make_model("provider/model")
    clock = FakeClock()
    runtime = ProviderRuntimeStateService(clock)
    asyncio.run(runtime.set_cooldown("provider", 1, model_id=model.id))
    clock.now += 1
    release_started = asyncio.Event()
    allow_release = asyncio.Event()
    original_release = runtime.release_recovery_lease

    async def delayed_release(target_lease):
        release_started.set()
        await allow_release.wait()
        await original_release(target_lease)

    runtime.release_recovery_lease = delayed_release

    async def raw_timeout(target, messages):
        raise TimeoutError("raw provider timeout")

    router = make_router(
        [model],
        FakeProvider(raw_timeout),
        clock=clock,
        runtime=runtime,
        policy=RetryPolicy(request_timeout_seconds=5),
    )

    async def complete_with_delayed_cleanup():
        started = time.monotonic()
        with pytest.raises(TimeoutError, match="raw provider timeout"):
            await router.complete([{"role": "user", "content": "hello"}])
        elapsed = time.monotonic() - started
        assert release_started.is_set()
        assert elapsed < 0.15
        cleanup_tasks = tuple(router._lease_cleanup_tasks.values())
        assert len(cleanup_tasks) == 1
        allow_release.set()
        await asyncio.gather(*cleanup_tasks)
        await asyncio.sleep(0)
        assert not router._lease_cleanup_tasks
        return await runtime.acquire_recovery_lease("provider", model_id=model.id)

    replacement = asyncio.run(complete_with_delayed_cleanup())

    assert replacement is not None


def test_cancellation_after_provider_lease_acquisition_releases_lease() -> None:
    model = make_model("provider/model")
    clock = FakeClock()
    runtime = ProviderRuntimeStateService(clock)
    asyncio.run(runtime.set_cooldown("provider", 1))
    asyncio.run(runtime.set_cooldown("provider", 1, model_id=model.id))
    clock.now += 1
    router = make_router([model], FakeProvider(return_reply), clock=clock, runtime=runtime)
    model_recovery_check_started = asyncio.Event()
    original_recovery_required = runtime.recovery_required

    async def pause_before_model_lease(provider_id, *, model_id=None):
        if model_id is not None:
            model_recovery_check_started.set()
            await asyncio.Event().wait()
        return await original_recovery_required(provider_id, model_id=model_id)

    runtime.recovery_required = pause_before_model_lease

    async def cancel_admission():
        admission = asyncio.create_task(
            router._admit(model, clock.monotonic() + 10)
        )
        await model_recovery_check_started.wait()
        admission.cancel()
        with pytest.raises(asyncio.CancelledError):
            await admission
        return await runtime.acquire_recovery_lease("provider")

    replacement = asyncio.run(cancel_admission())

    assert replacement is not None


def test_cancellation_during_lease_cleanup_does_not_strand_lease() -> None:
    model = make_model("provider/model")
    clock = FakeClock()
    runtime = ProviderRuntimeStateService(clock)
    asyncio.run(runtime.set_cooldown("provider", 1, model_id=model.id))
    clock.now += 1
    lease = asyncio.run(runtime.acquire_recovery_lease("provider", model_id=model.id))
    assert lease is not None
    router = make_router([model], FakeProvider(return_reply), clock=clock, runtime=runtime)
    release_started = asyncio.Event()
    allow_release = asyncio.Event()
    original_release = runtime.release_recovery_lease

    async def delayed_release(target_lease):
        release_started.set()
        await allow_release.wait()
        await original_release(target_lease)

    runtime.release_recovery_lease = delayed_release

    async def cancel_cleanup():
        cleanup = asyncio.create_task(
            router._release_leases_cancellation_safe((lease,))
        )
        await release_started.wait()
        cleanup.cancel()
        allow_release.set()
        with pytest.raises(asyncio.CancelledError):
            await cleanup
        return await original_release(lease), await runtime.acquire_recovery_lease(
            "provider", model_id=model.id
        )

    _, replacement = asyncio.run(cancel_cleanup())

    assert replacement is not None


def test_concurrent_half_open_requests_admit_only_one_probe() -> None:
    model = make_model("provider/model")
    clock = FakeClock()
    runtime = ProviderRuntimeStateService(clock)
    asyncio.run(runtime.set_cooldown("provider", 1, model_id=model.id))
    clock.now += 1
    started = asyncio.Event()
    finish = asyncio.Event()

    async def wait_for_finish(target, messages):
        started.set()
        await finish.wait()
        return ProviderReply("recovered")

    provider = FakeProvider(wait_for_finish)
    router = make_router([model], provider, clock=clock, runtime=runtime)

    async def concurrent_requests():
        first = asyncio.create_task(
            router.complete([{"role": "user", "content": "first"}])
        )
        await started.wait()
        with pytest.raises(NoEligibleModelError):
            await router.complete([{"role": "user", "content": "second"}])
        finish.set()
        return await first

    routed = asyncio.run(concurrent_requests())

    assert provider.calls == ["provider/model"]
    assert routed.reply.content == "recovered"
    assert (
        asyncio.run(runtime.model_snapshot("provider", model.id)).state
        is RuntimeState.HEALTHY
    )


def test_failed_half_open_probe_reopens_target_without_retry() -> None:
    model = make_model("provider/model")
    clock = FakeClock()
    runtime = ProviderRuntimeStateService(clock)
    asyncio.run(runtime.set_cooldown("provider", 1, model_id=model.id))
    clock.now += 1

    async def fail_probe(target, messages):
        raise ProviderTransientError("safe", status_code=503)

    provider = FakeProvider(fail_probe)
    router = make_router(
        [model],
        provider,
        clock=clock,
        runtime=runtime,
        policy=RetryPolicy(
            max_retries_per_target=3,
            transient_cooldown_seconds=5,
        ),
    )

    with pytest.raises(AllProvidersFailedError):
        asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    state = asyncio.run(runtime.model_snapshot("provider", model.id))
    assert provider.calls == ["provider/model"]
    assert state.state is RuntimeState.UNAVAILABLE
    assert state.cooldown_until == clock.utcnow() + timedelta(seconds=5)
    assert asyncio.run(runtime.target_cooling_down("provider", model_id=model.id))


def test_provider_half_open_success_marks_provider_and_model_healthy() -> None:
    model = make_model("provider/model")
    clock = FakeClock()
    runtime = ProviderRuntimeStateService(clock)
    asyncio.run(runtime.set_cooldown("provider", 1))
    clock.now += 1
    router = make_router([model], FakeProvider(return_reply), clock=clock, runtime=runtime)

    routed = asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    assert routed.model.id == model.id
    assert (
        asyncio.run(runtime.provider_snapshot("provider")).state
        is RuntimeState.HEALTHY
    )
    assert (
        asyncio.run(runtime.model_snapshot("provider", model.id)).state
        is RuntimeState.HEALTHY
    )


def test_stale_half_open_success_cannot_overwrite_new_failure() -> None:
    model = make_model("provider/model")
    clock = FakeClock()
    runtime = ProviderRuntimeStateService(clock)
    asyncio.run(runtime.set_cooldown("provider", 1, model_id=model.id))
    clock.now += 1
    started = asyncio.Event()
    finish = asyncio.Event()

    async def wait_for_finish(target, messages):
        started.set()
        await finish.wait()
        return ProviderReply("stale success")

    provider = FakeProvider(wait_for_finish)
    router = make_router([model], provider, clock=clock, runtime=runtime)

    async def run_stale_probe():
        request = asyncio.create_task(
            router.complete([{"role": "user", "content": "hello"}])
        )
        await started.wait()
        await runtime.record_failure(
            "provider",
            model.id,
            ProviderConnectionError("newer failure"),
        )
        finish.set()
        with pytest.raises(NoEligibleModelError):
            await request

    asyncio.run(run_stale_probe())

    state = asyncio.run(runtime.model_snapshot("provider", model.id))
    assert state.state is RuntimeState.DEGRADED
    assert state.last_error_category == "network"


def test_provider_failure_invalidates_model_probe_result() -> None:
    model = make_model("provider/model")
    clock = FakeClock()
    runtime = ProviderRuntimeStateService(clock)
    asyncio.run(runtime.set_cooldown("provider", 1, model_id=model.id))
    clock.now += 1
    started = asyncio.Event()
    finish = asyncio.Event()

    async def wait_for_finish(target, messages):
        started.set()
        await finish.wait()
        return ProviderReply("stale success")

    router = make_router(
        [model],
        FakeProvider(wait_for_finish),
        clock=clock,
        runtime=runtime,
    )

    async def run_with_provider_failure():
        request = asyncio.create_task(
            router.complete([{"role": "user", "content": "hello"}])
        )
        await started.wait()
        await runtime.record_failure(
            "provider",
            model.id,
            ProviderAuthenticationError("safe", status_code=401),
        )
        finish.set()
        with pytest.raises(NoEligibleModelError):
            await request

    asyncio.run(run_with_provider_failure())

    assert (
        asyncio.run(runtime.provider_snapshot("provider")).state
        is RuntimeState.UNAVAILABLE
    )


def test_no_eligible_candidates_returns_safe_error() -> None:
    model = make_model("provider/model")
    runtime = ProviderRuntimeStateService()
    asyncio.run(
        runtime.record_failure(
            "provider",
            model.id,
            ProviderInvalidRequestError("synthetic private detail", status_code=400),
        )
    )
    router = make_router([model], FakeProvider(return_reply), runtime=runtime)

    with pytest.raises(NoEligibleModelError) as error:
        asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    assert str(error.value) == "No eligible model is currently available."


def test_successful_primary_attempt_records_usage_and_ordinals() -> None:
    model = make_model("provider/model")
    recorder = RecordingInstrumentation()
    usage = ProviderUsage(
        prompt_tokens=4,
        completion_tokens=6,
        total_tokens=10,
        usage_source=UsageSource.UNKNOWN,
    )

    async def return_with_usage(target, messages):
        return ProviderReply("answer", usage=usage)

    router = make_router(
        [model],
        FakeProvider(return_with_usage),
        instrumentation_recorder=recorder,
    )
    request_context = create_request_context(None)
    routed = asyncio.run(
        router.complete(
            [{"role": "user", "content": "hello"}],
            request_context=request_context,
        )
    )

    assert routed.reply.content == "answer"
    assert len(recorder.attempts) == 1
    attempt = recorder.attempts[0]
    assert attempt.request_id == request_context.request_id
    assert attempt.worker_instance_id == request_context.worker_instance_id
    assert attempt.provider_id == "provider"
    assert attempt.model_id == model.id
    assert attempt.candidate_ordinal == 1
    assert attempt.candidate_type == "primary"
    assert attempt.attempt_ordinal == 1
    assert attempt.retry_ordinal == 0
    assert attempt.outcome is AttemptOutcome.SUCCEEDED
    assert attempt.prompt_tokens == 4
    assert attempt.completion_tokens == 6
    assert attempt.total_tokens == 10
    assert attempt.usage_source is UsageSource.UNKNOWN
    assert attempt.ended_at >= attempt.started_at
    assert attempt.duration_ms >= 0


def test_missing_usage_is_recorded_as_nullable_attempt_fields() -> None:
    model = make_model("provider/model")
    recorder = RecordingInstrumentation()
    router = make_router(
        [model],
        FakeProvider(return_reply),
        instrumentation_recorder=recorder,
    )

    asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    attempt = recorder.attempts[0]
    assert attempt.outcome is AttemptOutcome.SUCCEEDED
    assert attempt.prompt_tokens is None
    assert attempt.completion_tokens is None
    assert attempt.total_tokens is None
    assert attempt.usage_source is None


def test_retry_ordinals_follow_provider_attempt_order() -> None:
    model = make_model("provider/model")
    recorder = RecordingInstrumentation()
    calls = 0

    async def fail_once(target, messages):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ProviderConnectionError("safe")
        return ProviderReply("recovered")

    router = make_router(
        [model],
        FakeProvider(fail_once),
        instrumentation_recorder=recorder,
        policy=RetryPolicy(max_retries_per_target=1, backoff_base_seconds=0),
    )
    routed = asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    assert routed.reply.content == "recovered"
    assert [attempt.attempt_ordinal for attempt in recorder.attempts] == [1, 2]
    assert [attempt.retry_ordinal for attempt in recorder.attempts] == [0, 1]
    assert [attempt.outcome for attempt in recorder.attempts] == [
        AttemptOutcome.PROVIDER_FAILED,
        AttemptOutcome.SUCCEEDED,
    ]
    assert len({attempt.attempt_id for attempt in recorder.attempts}) == 2


def test_primary_failure_and_fallback_attempt_are_distinguished() -> None:
    primary = make_model("provider/primary")
    backup = make_model("provider/backup")
    recorder = RecordingInstrumentation()

    async def fail_primary(target, messages):
        if target.id == primary.id:
            raise ProviderInvalidRequestError("safe", status_code=400)
        return ProviderReply(
            "backup answer",
            ProviderUsage(prompt_tokens=12, usage_source=UsageSource.UNKNOWN),
        )

    router = make_router(
        [primary, backup],
        FakeProvider(fail_primary),
        instrumentation_recorder=recorder,
    )
    routed = asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    assert routed.model.id == backup.id
    assert routed.fallback_used is True
    assert [attempt.model_id for attempt in recorder.attempts] == [
        primary.id,
        backup.id,
    ]
    assert [attempt.candidate_ordinal for attempt in recorder.attempts] == [1, 2]
    assert [attempt.candidate_type for attempt in recorder.attempts] == [
        "primary",
        "fallback",
    ]
    assert recorder.attempts[0].prompt_tokens is None
    assert recorder.attempts[1].prompt_tokens == 12


def test_total_provider_failure_records_each_actual_attempt() -> None:
    models = [make_model("provider/one"), make_model("provider/two")]
    recorder = RecordingInstrumentation()

    async def always_fail(target, messages):
        raise ProviderInvalidRequestError("safe", status_code=400)

    router = make_router(
        models,
        FakeProvider(always_fail),
        instrumentation_recorder=recorder,
    )

    with pytest.raises(AllProvidersFailedError):
        asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    assert [attempt.model_id for attempt in recorder.attempts] == [
        model.id for model in models
    ]
    assert all(attempt.outcome is AttemptOutcome.PROVIDER_FAILED for attempt in recorder.attempts)
    assert all(attempt.error_category == "invalid_request" for attempt in recorder.attempts)
    assert all(attempt.status_code == 400 for attempt in recorder.attempts)


def test_provider_deadline_records_attempt_timeout() -> None:
    model = make_model("provider/model")
    recorder = RecordingInstrumentation()
    provider_started = asyncio.Event()

    async def wait_forever(target, messages):
        provider_started.set()
        await asyncio.Event().wait()

    router = make_router(
        [model],
        FakeProvider(wait_forever),
        instrumentation_recorder=recorder,
        policy=RetryPolicy(max_retries_per_target=0, request_timeout_seconds=0.01),
    )

    async def run_request():
        with pytest.raises(RequestDeadlineExceededError):
            await router.complete([{"role": "user", "content": "hello"}])
        await provider_started.wait()
        await asyncio.sleep(0)

    asyncio.run(run_request())

    assert recorder.attempts
    assert recorder.attempts[0].outcome is AttemptOutcome.DEADLINE_EXCEEDED
    assert recorder.attempts[0].error_category == "timeout"


def test_cancellation_records_attempt_and_propagates() -> None:
    model = make_model("provider/model")
    recorder = RecordingInstrumentation()
    provider_started = asyncio.Event()

    async def wait_for_cancel(target, messages):
        provider_started.set()
        await asyncio.Event().wait()

    router = make_router(
        [model],
        FakeProvider(wait_for_cancel),
        instrumentation_recorder=recorder,
    )

    async def cancel_request():
        request = asyncio.create_task(
            router.complete([{"role": "user", "content": "hello"}])
        )
        await provider_started.wait()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        await asyncio.sleep(0)

    asyncio.run(cancel_request())

    assert len(recorder.attempts) == 1
    assert recorder.attempts[0].outcome is AttemptOutcome.CANCELLED


def test_late_provider_completion_uses_original_attempt_id_and_usage() -> None:
    model = make_model("provider/model")
    recorder = RecordingInstrumentation()
    cancellation_seen = asyncio.Event()
    release_provider = asyncio.Event()
    provider_finished = asyncio.Event()
    usage = ProviderUsage(
        prompt_tokens=9,
        completion_tokens=3,
        usage_source=UsageSource.GATEWAY_REPORTED,
    )

    async def suppress_cancellation(target, messages):
        try:
            await release_provider.wait()
        except asyncio.CancelledError:
            cancellation_seen.set()
            await release_provider.wait()
        finally:
            provider_finished.set()
        return ProviderReply("late answer", usage=usage)

    router = make_router(
        [model],
        FakeProvider(suppress_cancellation),
        instrumentation_recorder=recorder,
        policy=RetryPolicy(max_retries_per_target=0, request_timeout_seconds=0.01),
    )

    async def timeout_then_finish_late():
        with pytest.raises(RequestDeadlineExceededError):
            await router.complete([{"role": "user", "content": "hello"}])
        await cancellation_seen.wait()
        assert len(recorder.attempts) == 1
        timed_out_attempt_id = recorder.attempts[0].attempt_id
        release_provider.set()
        await provider_finished.wait()
        await asyncio.sleep(0)
        return timed_out_attempt_id

    attempt_id = asyncio.run(timeout_then_finish_late())

    assert [attempt.outcome for attempt in recorder.attempts] == [
        AttemptOutcome.DEADLINE_EXCEEDED,
        AttemptOutcome.LATE_COMPLETED,
    ]
    late_event = recorder.attempts[1]
    assert late_event.attempt_id == attempt_id
    assert late_event.prompt_tokens == 9
    assert late_event.completion_tokens == 3
    assert late_event.usage_source is UsageSource.GATEWAY_REPORTED


def test_capacity_rejection_does_not_create_provider_attempt(monkeypatch) -> None:
    monkeypatch.setattr("app.router.MAX_PROVIDER_TASKS", 0)
    model = make_model("provider/model")
    recorder = RecordingInstrumentation()
    router = make_router(
        [model],
        FakeProvider(return_reply),
        instrumentation_recorder=recorder,
    )

    with pytest.raises(ProviderCapacityExceededError):
        asyncio.run(router.complete([{"role": "user", "content": "hello"}]))

    assert recorder.attempts == []


def test_concurrent_requests_keep_attempt_ids_and_usage_associated() -> None:
    model = make_model("provider/model")
    recorder = RecordingInstrumentation()
    both_started = asyncio.Event()
    started_count = 0

    async def return_request_specific_usage(target, messages):
        nonlocal started_count
        text = messages[-1]["content"]
        started_count += 1
        if started_count == 2:
            both_started.set()
        await both_started.wait()
        count = 101 if text == "first" else 202
        return ProviderReply(
            f"response-{text}",
            ProviderUsage(prompt_tokens=count, usage_source=UsageSource.UNKNOWN),
        )

    router = make_router(
        [model],
        FakeProvider(return_request_specific_usage),
        instrumentation_recorder=recorder,
    )
    first_context = create_request_context(None)
    second_context = create_request_context(None)

    async def run_concurrently():
        return await asyncio.gather(
            router.complete(
                [{"role": "user", "content": "first"}],
                request_context=first_context,
            ),
            router.complete(
                [{"role": "user", "content": "second"}],
                request_context=second_context,
            ),
        )

    replies = asyncio.run(run_concurrently())
    by_request = {event.request_id: event for event in recorder.attempts}

    assert {reply.reply.content for reply in replies} == {
        "response-first",
        "response-second",
    }
    assert len(by_request) == 2
    assert by_request[first_context.request_id].prompt_tokens == 101
    assert by_request[second_context.request_id].prompt_tokens == 202
