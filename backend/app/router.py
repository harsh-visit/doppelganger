import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TypeVar

from app.config import ModelConfig
from app.model_ranker import ModelRanker
from app.task_classifier import TaskClassifier, TaskType
from app.instrumentation import (
    AttemptOutcome,
    ChatRequestContext,
    InstrumentationRecorder,
    LoggingInstrumentationRecorder,
    ProviderAttemptContext,
    ProviderAttemptEvent,
    create_attempt_context,
    create_request_context,
    enqueue_instrumentation_log,
    record_attempt_safely,
    safe_error_category,
    usage_fields,
)
from app.providers.base import (
    Provider,
    ProviderConnectionError,
    ProviderError,
    ProviderRateLimitError,
    ProviderReply,
    ProviderTimeoutError,
    ProviderTransientError,
)
from app.registry import ModelRegistry
from app.runtime_state import (
    ProviderRuntimeStateService,
    RecoveryLease,
    RuntimeAdmission,
)
from app.system_instructions import SYSTEM_INSTRUCTIONS

logger = logging.getLogger(__name__)
_T = TypeVar("_T")
MAX_PROVIDER_TASKS = 20
REQUEST_CLEANUP_ALLOWANCE_SECONDS = 0.1
PROVIDER_SHUTDOWN_GRACE_SECONDS = 0.5


def _log_background(level: int, message: str, extra: dict[str, object]) -> None:
    enqueue_instrumentation_log(
        level,
        message,
        extra,
        logger_name=logger.name,
    )


class NoConfiguredProviderError(RuntimeError):
    pass


class NoSuchModelError(LookupError):
    pass


class NoEligibleModelError(RuntimeError):
    pass


class RequestDeadlineExceededError(TimeoutError):
    pass


class ProviderCapacityExceededError(RuntimeError):
    pass


class RouterShuttingDownError(RuntimeError):
    pass


class AllProvidersFailedError(RuntimeError):
    pass


class _AttemptDeadlineExceeded(Exception):
    pass


@dataclass(frozen=True)
class RetryPolicy:
    max_retries_per_target: int = 1
    max_total_attempts: int = 6
    request_timeout_seconds: float = 45.0
    backoff_base_seconds: float = 0.25
    backoff_max_seconds: float = 2.0
    backoff_jitter_seconds: float = 0.1
    transient_cooldown_seconds: float = 1.0
    rate_limit_cooldown_seconds: float = 30.0


@dataclass(frozen=True)
class RoutedReply:
    model: ModelConfig
    reply: ProviderReply
    fallback_used: bool
    route_reason: str | None = None


@dataclass(slots=True)
class _ProviderTaskInstrumentation:
    context: ProviderAttemptContext
    started_at: datetime
    started_monotonic: float
    abandoned: bool = False
    late_recorded: bool = False


class ModelRouter:
    def __init__(
        self,
        registry: ModelRegistry,
        provider: Provider,
        runtime_state: ProviderRuntimeStateService | None = None,
        *,
        retry_policy: RetryPolicy | None = None,
        instrumentation_recorder: InstrumentationRecorder | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        random_value: Callable[[], float] = random.random,
        task_classifier: TaskClassifier | None = None,
        model_ranker: ModelRanker | None = None,
        context_output_reserve_tokens: int = 1024,
    ) -> None:
        self.registry = registry
        self.task_classifier = task_classifier or TaskClassifier()
        self.model_ranker = model_ranker or ModelRanker()
        self.context_output_reserve_tokens = context_output_reserve_tokens
        self.provider = provider
        self.runtime_state = runtime_state or ProviderRuntimeStateService()
        self.retry_policy = retry_policy or RetryPolicy()
        self.instrumentation_recorder = (
            instrumentation_recorder
            if instrumentation_recorder is not None
            else LoggingInstrumentationRecorder()
        )
        self._monotonic = monotonic
        self._sleep = sleep
        self._random_value = random_value
        self._retry_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._provider_tasks: set[asyncio.Task[ProviderReply]] = set()
        self._abandoned_provider_tasks: set[asyncio.Task[ProviderReply]] = set()
        self._lease_cleanup_tasks: dict[
            tuple[RecoveryLease, ...], asyncio.Task[None]
        ] = {}
        self._closed = False

    async def complete(
        self,
        messages: list[dict[str, Any]],
        requested_model_id: str | None = None,
        *,
        request_context: ChatRequestContext | None = None,
        requires_vision: bool = False,
    ) -> RoutedReply:
        if self._closed:
            raise RouterShuttingDownError("The model router is shutting down.")
        request_context = request_context or create_request_context(requested_model_id)
        deadline = self._monotonic() + self.retry_policy.request_timeout_seconds
        cleanup_deadline = deadline + REQUEST_CLEANUP_ALLOWANCE_SECONDS
        latest_user_message = next(
            (
                message.get("content", "")
                for message in reversed(messages)
                if message.get("role") == "user"
            ),
            "",
        )
        if isinstance(latest_user_message, list):
            latest_user_message = " ".join(
                str(part.get("text", ""))
                for part in latest_user_message
                if isinstance(part, dict) and part.get("type") == "text"
            )
        task = self.task_classifier.classify(latest_user_message)
        provider_messages = [
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            *(message for message in messages if message.get("role") != "system"),
        ]
        required_context_tokens = (
            self.model_ranker.estimate_prompt_tokens(provider_messages)
            + self.context_output_reserve_tokens
        )
        candidates = self._candidates(
            requested_model_id,
            task,
            required_context_tokens=required_context_tokens,
            requires_vision=requires_vision,
        )
        intended_model_id = requested_model_id or candidates[0].id
        primary_outcome: tuple[str, str] | None = None
        errors: list[ProviderError] = []
        attempts = 0

        for index, model in enumerate(candidates):
            if self._closed:
                raise RouterShuttingDownError("The model router is shutting down.")
            self._ensure_before_deadline(deadline)
            leases, admission, skip_reason = await self._admit(model, deadline)
            if skip_reason is not None:
                if model.id == intended_model_id and primary_outcome is None:
                    primary_outcome = ("skipped", skip_reason)
                continue

            target_retries = 0
            retry_lock: asyncio.Lock | None = None
            try:
                while attempts < self.retry_policy.max_total_attempts:
                    if self._closed:
                        raise RouterShuttingDownError(
                            "The model router is shutting down."
                        )
                    self._ensure_before_deadline(deadline)
                    if len(self._provider_tasks) >= MAX_PROVIDER_TASKS:
                        _log_background(
                            logging.WARNING,
                            "Provider task capacity exhausted",
                            {"task_count": len(self._provider_tasks)},
                        )
                        raise ProviderCapacityExceededError(
                            "Provider capacity is saturated; retry later."
                        )
                    attempts += 1
                    deadline_expired = False
                    attempt_context = create_attempt_context(
                        request_context,
                        provider_id=model.provider_id,
                        model_id=model.id,
                        candidate_ordinal=index + 1,
                        candidate_type="primary" if index == 0 else "fallback",
                        attempt_ordinal=attempts,
                        retry_ordinal=target_retries,
                    )
                    try:
                        reply = await self._provider_attempt(
                            model,
                            provider_messages,
                            deadline,
                            attempt_context,
                        )
                    except _AttemptDeadlineExceeded:
                        error: ProviderError = ProviderTimeoutError(
                            "The provider attempt exceeded the request deadline."
                        )
                        deadline_expired = True
                    except ProviderError as provider_error:
                        error = provider_error
                    else:
                        try:
                            await self._await_before_deadline(
                                lambda model=model, admission=admission, leases=leases: self.runtime_state.record_success(
                                    model.provider_id,
                                    model.id,
                                    admission=admission,
                                    recovery_leases=leases,
                                ),
                                deadline,
                            )
                        except RuntimeError:
                            if admission is None and not leases:
                                raise
                            _log_background(
                                logging.WARNING,
                                "Stale recovery result ignored",
                                {
                                    "model_id": model.id,
                                    "provider": model.provider_id,
                                    "error_category": "stale_admission",
                                    "status_code": None,
                                },
                            )
                            if leases:
                                if model.id == intended_model_id:
                                    primary_outcome = ("skipped", "state_changed")
                                break
                        fallback_used = model.id != intended_model_id
                        return RoutedReply(
                            model,
                            reply,
                            fallback_used,
                            self._route_reason(primary_outcome, fallback_used),
                        )

                    retryable = isinstance(
                        error,
                        (
                            ProviderTimeoutError,
                            ProviderConnectionError,
                            ProviderTransientError,
                        ),
                    )
                    failure_recorded = False
                    if (
                        retryable
                        and not deadline_expired
                        and not leases
                        and target_retries < self.retry_policy.max_retries_per_target
                        and attempts < self.retry_policy.max_total_attempts
                    ):
                        if retry_lock is None:
                            candidate_lock = self._retry_locks.setdefault(
                                (model.provider_id, model.id), asyncio.Lock()
                            )
                            if not candidate_lock.locked():
                                await candidate_lock.acquire()
                                retry_lock = candidate_lock
                        if retry_lock is not None:
                            delay = self._retry_delay(target_retries)
                            if delay >= self._remaining(deadline):
                                error = await self._record_failure_before_deadline(
                                    model,
                                    error,
                                    self.retry_policy.transient_cooldown_seconds,
                                    admission,
                                    leases,
                                    deadline,
                                    cleanup_deadline,
                                )
                                failure_recorded = True
                            sleep_expired = await self._sleep_before_deadline(
                                delay,
                                deadline,
                            )
                            if failure_recorded:
                                deadline_expired = True
                            elif not sleep_expired:
                                target_retries += 1
                                continue
                            else:
                                deadline_expired = True

                    cooldown = None
                    if isinstance(error, ProviderRateLimitError):
                        cooldown = self.retry_policy.rate_limit_cooldown_seconds
                    elif retryable:
                        cooldown = self.retry_policy.transient_cooldown_seconds
                    if deadline_expired or self._monotonic() >= deadline:
                        if not failure_recorded:
                            error = await self._record_failure_before_deadline(
                                model,
                                error,
                                cooldown,
                                admission,
                                leases,
                                None,
                                cleanup_deadline,
                            )
                        errors.append(error)
                        raise RequestDeadlineExceededError(
                            "The chat request exceeded its deadline."
                        )
                    if not failure_recorded:
                        error = await self._record_failure_before_deadline(
                            model,
                            error,
                            cooldown,
                            admission,
                            leases,
                            deadline,
                            cleanup_deadline,
                        )
                    if model.id == intended_model_id and primary_outcome is None:
                        primary_outcome = ("failed", self._safe_category(error.category))
                    errors.append(error)
                    provider_state = await self._await_before_deadline(
                        lambda model=model: self.runtime_state.provider_snapshot(
                            model.provider_id
                        ),
                        deadline,
                    )
                    later_candidates = candidates[index + 1 :]
                    fallback_available = any(
                        self.registry.configured(candidate)
                        and (
                            provider_state.state.value != "unavailable"
                            or candidate.provider_id != model.provider_id
                        )
                        for candidate in later_candidates
                    )
                    _log_background(
                        logging.WARNING,
                        "Model request failed; trying the next configured model",
                        {
                            "model_id": model.id,
                            "provider": model.provider_id,
                            "error_category": error.category,
                            "status_code": error.status_code,
                            "attempt": attempts,
                            "fallback_available": fallback_available,
                        },
                    )
                    if deadline_expired or self._monotonic() >= deadline:
                        raise RequestDeadlineExceededError(
                            "The chat request exceeded its deadline."
                        )
                    break
            finally:
                if retry_lock is not None and retry_lock.locked():
                    retry_lock.release()
                await self._release_leases_cancellation_safe(
                    leases,
                    cleanup_deadline,
                )

            if attempts >= self.retry_policy.max_total_attempts:
                break

        self._ensure_before_deadline(deadline)
        if errors:
            raise AllProvidersFailedError("All configured model providers failed.") from errors[-1]
        if primary_outcome is not None:
            raise NoEligibleModelError("No eligible model is currently available.")
        raise NoConfiguredProviderError(
            "No configured model provider is available. Configure a model and its provider "
            "credentials in the backend environment."
        )

    async def _admit(
        self, model: ModelConfig, deadline: float
    ) -> tuple[tuple[RecoveryLease, ...], RuntimeAdmission | None, str | None]:
        if model.quota_exhausted:
            return (), None, "quota_exhausted"
        if not self.registry.configured(model):
            return (), None, "unconfigured"
        leases: list[RecoveryLease] = []
        try:
            provider_snapshot = await self._await_before_deadline(
                lambda: self.runtime_state.provider_snapshot(model.provider_id),
                deadline,
            )
            model_snapshot = await self._await_before_deadline(
                lambda: self.runtime_state.model_snapshot(model.provider_id, model.id),
                deadline,
            )
            if await self._await_before_deadline(
                lambda: self.runtime_state.target_cooling_down(model.provider_id),
                deadline,
            ):
                return (), None, "provider_cooldown"
            if await self._await_before_deadline(
                lambda: self.runtime_state.target_cooling_down(
                    model.provider_id, model_id=model.id
                ),
                deadline,
            ):
                return (), None, "model_cooldown"
            if provider_snapshot.state.value == "unavailable":
                return (), None, "provider_unavailable"
            if model_snapshot.state.value == "unavailable":
                return (), None, "model_unavailable"

            for model_id in (None, model.id):
                if not await self._await_before_deadline(
                    lambda model_id=model_id: self.runtime_state.recovery_required(
                        model.provider_id, model_id=model_id
                    ),
                    deadline,
                ):
                    continue
                lease = await self._await_result_before_deadline(
                    lambda model_id=model_id: self.runtime_state.acquire_recovery_lease(
                        model.provider_id, model_id=model_id
                    ),
                    deadline,
                )
                if lease is None:
                    await self._release_leases_cancellation_safe(
                        tuple(leases),
                        deadline + REQUEST_CLEANUP_ALLOWANCE_SECONDS,
                    )
                    leases.clear()
                    return (), None, "recovery_probe_in_progress"
                leases.append(lease)
                self._ensure_before_deadline(deadline)

            admission = await self._await_before_deadline(
                lambda: self.runtime_state.capture_admission(
                    model.provider_id,
                    model.id,
                    recovery_leases=tuple(leases),
                ),
                deadline,
            )
            if admission is None:
                await self._release_leases_cancellation_safe(
                    tuple(leases),
                    deadline + REQUEST_CLEANUP_ALLOWANCE_SECONDS,
                )
                leases.clear()
                return (), None, "state_changed_during_admission"
            return tuple(leases), admission, None
        except BaseException:
            await self._release_leases_cancellation_safe(
                tuple(leases),
                deadline + REQUEST_CLEANUP_ALLOWANCE_SECONDS,
            )
            raise

    async def _await_before_deadline(
        self,
        operation: Callable[[], Awaitable[_T]],
        deadline: float,
    ) -> _T:
        remaining = self._remaining(deadline)
        timeout = asyncio.timeout(remaining)
        try:
            async with timeout:
                result = await operation()
        except TimeoutError as error:
            if timeout.expired():
                raise RequestDeadlineExceededError(
                    "The chat request exceeded its deadline."
                ) from error
            raise
        self._ensure_before_deadline(deadline)
        return result

    async def _await_result_before_deadline(
        self,
        operation: Callable[[], Awaitable[_T]],
        deadline: float,
    ) -> _T:
        timeout = asyncio.timeout(self._remaining(deadline))
        try:
            async with timeout:
                return await operation()
        except TimeoutError as error:
            if timeout.expired():
                raise RequestDeadlineExceededError(
                    "The chat request exceeded its deadline."
                ) from error
            raise

    async def _record_failure_before_deadline(
        self,
        model: ModelConfig,
        error: ProviderError,
        cooldown: float | None,
        admission: RuntimeAdmission | None,
        leases: tuple[RecoveryLease, ...],
        deadline: float | None,
        cleanup_deadline: float,
    ) -> ProviderError:
        async def record_failure(current_error: ProviderError) -> None:
            if deadline is None:
                remaining = max(0.0, cleanup_deadline - self._monotonic())
                if remaining == 0:
                    return
                timeout = asyncio.timeout(remaining)
                try:
                    async with timeout:
                        await self.runtime_state.record_failure(
                            model.provider_id,
                            model.id,
                            current_error,
                            cooldown_seconds=cooldown,
                            admission=admission,
                            recovery_leases=leases,
                        )
                except TimeoutError:
                    if not timeout.expired():
                        raise
                    _log_background(
                        logging.WARNING,
                        "Runtime failure recording exceeded cleanup allowance",
                        {
                            "model_id": model.id,
                            "provider": model.provider_id,
                            "error_category": current_error.category,
                        },
                    )
                return
            await self._await_before_deadline(
                lambda: self.runtime_state.record_failure(
                    model.provider_id,
                    model.id,
                    current_error,
                    cooldown_seconds=cooldown,
                    admission=admission,
                    recovery_leases=leases,
                ),
                deadline,
            )

        try:
            await record_failure(error)
        except ValueError:
            if not isinstance(error, ProviderRateLimitError) or error.retry_after is None:
                raise
            error = ProviderRateLimitError(
                "Provider rate limit reached.",
                status_code=error.status_code,
            )
            await record_failure(error)
        except RuntimeError:
            if admission is None and not leases:
                raise
            _log_background(
                logging.WARNING,
                "Stale provider failure ignored",
                {
                    "model_id": model.id,
                    "provider": model.provider_id,
                    "error_category": error.category,
                    "status_code": error.status_code,
                },
            )
        return error

    async def _provider_attempt(
        self,
        model: ModelConfig,
        messages: list[dict[str, str]],
        deadline: float,
        attempt_context: ProviderAttemptContext,
    ) -> ProviderReply:
        if self._closed:
            raise RouterShuttingDownError("The model router is shutting down.")
        if len(self._provider_tasks) >= MAX_PROVIDER_TASKS:
            raise ProviderCapacityExceededError(
                "Provider capacity is saturated; retry later."
            )
        remaining = self._remaining(deadline)
        tracking = _ProviderTaskInstrumentation(
            context=attempt_context,
            started_at=datetime.now(UTC),
            started_monotonic=self._monotonic(),
        )
        task = asyncio.create_task(self.provider.complete(model, messages))
        self._provider_tasks.add(task)
        task.add_done_callback(
            lambda completed, tracking=tracking: self._provider_task_done(
                completed, tracking
            )
        )
        timeout = asyncio.timeout(remaining)
        try:
            async with timeout:
                reply = await asyncio.shield(task)
        except TimeoutError as error:
            if not timeout.expired():
                self._record_attempt(
                    tracking,
                    AttemptOutcome.PROVIDER_FAILED,
                    error_category="provider_error",
                )
                raise
            self._record_attempt(
                tracking,
                AttemptOutcome.DEADLINE_EXCEEDED,
                error_category="timeout",
            )
            self._cancel_provider_task(task, tracking)
            raise _AttemptDeadlineExceeded from error
        except asyncio.CancelledError:
            self._record_attempt(
                tracking,
                AttemptOutcome.CANCELLED,
                error_category="provider_error",
            )
            self._cancel_provider_task(task, tracking)
            raise
        except ProviderError as error:
            self._record_attempt(
                tracking,
                AttemptOutcome.PROVIDER_FAILED,
                error_category=safe_error_category(error.category),
                status_code=error.status_code,
            )
            raise
        except Exception:
            self._record_attempt(
                tracking,
                AttemptOutcome.PROVIDER_FAILED,
                error_category="provider_error",
            )
            raise
        if self._monotonic() >= deadline:
            self._record_attempt(
                tracking,
                AttemptOutcome.DEADLINE_EXCEEDED,
                error_category="timeout",
            )
            self._cancel_provider_task(task, tracking)
            raise _AttemptDeadlineExceeded
        self._record_attempt(
            tracking,
            AttemptOutcome.SUCCEEDED,
            reply=reply,
        )
        return reply

    async def _sleep_before_deadline(self, duration: float, deadline: float) -> bool:
        remaining = self._remaining(deadline)
        timeout = asyncio.timeout(remaining)
        try:
            async with timeout:
                await self._sleep(min(duration, remaining))
        except TimeoutError:
            if not timeout.expired():
                raise
            return True
        return self._monotonic() >= deadline

    def _cancel_provider_task(
        self,
        task: asyncio.Task[ProviderReply],
        tracking: _ProviderTaskInstrumentation,
    ) -> None:
        tracking.abandoned = True
        if not task.done():
            self._abandoned_provider_tasks.add(task)
            task.cancel()
        else:
            self._record_late_provider_completion(task, tracking)

    def _provider_task_done(
        self,
        task: asyncio.Task[ProviderReply],
        tracking: _ProviderTaskInstrumentation,
    ) -> None:
        self._provider_tasks.discard(task)
        abandoned = tracking.abandoned or task in self._abandoned_provider_tasks
        self._abandoned_provider_tasks.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if abandoned and error is not None:
            _log_background(
                logging.WARNING,
                "Cancelled provider task completed with an error",
                {"error_type": type(error).__name__},
            )
        if abandoned:
            self._record_late_provider_completion(task, tracking, error=error)

    def _record_attempt(
        self,
        tracking: _ProviderTaskInstrumentation,
        outcome: AttemptOutcome,
        *,
        error_category: str | None = None,
        status_code: int | None = None,
        reply: ProviderReply | None = None,
    ) -> None:
        ended_at = datetime.now(UTC)
        duration_ms = max(
            0.0,
            (self._monotonic() - tracking.started_monotonic) * 1000,
        )
        prompt, completion, total, source = usage_fields(reply)
        context = tracking.context
        record_attempt_safely(
            self.instrumentation_recorder,
            ProviderAttemptEvent(
                attempt_id=context.attempt_id,
                request_id=context.request_id,
                worker_instance_id=context.worker_instance_id,
                provider_id=context.provider_id,
                model_id=context.model_id,
                candidate_ordinal=context.candidate_ordinal,
                candidate_type=context.candidate_type,
                attempt_ordinal=context.attempt_ordinal,
                retry_ordinal=context.retry_ordinal,
                outcome=outcome,
                started_at=tracking.started_at,
                ended_at=ended_at,
                duration_ms=duration_ms,
                error_category=(
                    safe_error_category(error_category)
                    if error_category is not None
                    else None
                ),
                status_code=status_code,
                prompt_tokens=prompt,
                completion_tokens=completion,
                total_tokens=total,
                usage_source=source,
                user_id=context.user_id,
                tenant_id=context.tenant_id,
            ),
        )

    def _record_late_provider_completion(
        self,
        task: asyncio.Task[ProviderReply],
        tracking: _ProviderTaskInstrumentation,
        *,
        error: BaseException | None = None,
    ) -> None:
        if tracking.late_recorded or task.cancelled():
            return
        if error is None:
            error = task.exception()
        tracking.late_recorded = True
        if error is None:
            self._record_attempt(
                tracking,
                AttemptOutcome.LATE_COMPLETED,
                reply=task.result(),
            )
            return
        provider_error = error if isinstance(error, ProviderError) else None
        self._record_attempt(
            tracking,
            AttemptOutcome.LATE_FAILED,
            error_category=(
                safe_error_category(provider_error.category)
                if provider_error is not None
                else "provider_error"
            ),
            status_code=(
                provider_error.status_code if provider_error is not None else None
            ),
        )

    async def _release_leases_cancellation_safe(
        self,
        leases: tuple[RecoveryLease, ...],
        cleanup_deadline: float | None = None,
    ) -> None:
        if not leases:
            return
        cleanup = self._lease_cleanup_tasks.get(leases)
        if cleanup is None or cleanup.done():
            cleanup = asyncio.create_task(self._release_leases(leases))
            self._lease_cleanup_tasks[leases] = cleanup
            cleanup.add_done_callback(
                lambda task, leases=leases: self._lease_cleanup_done(leases, task)
            )

        if cleanup_deadline is None:
            cleanup_deadline = (
                self._monotonic() + REQUEST_CLEANUP_ALLOWANCE_SECONDS
            )
        remaining_budget = min(
            REQUEST_CLEANUP_ALLOWANCE_SECONDS,
            max(0.0, cleanup_deadline - self._monotonic()),
        )
        loop_deadline = asyncio.get_running_loop().time() + remaining_budget
        cancellation_received = False
        while not cleanup.done():
            remaining = loop_deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                _log_background(
                    logging.WARNING,
                    "Recovery lease cleanup continues in the background",
                    {"lease_count": len(leases)},
                )
                break
            timeout = asyncio.timeout(remaining)
            try:
                async with timeout:
                    await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                cancellation_received = True
            except TimeoutError:
                if not timeout.expired():
                    raise
                _log_background(
                    logging.WARNING,
                    "Recovery lease cleanup exceeded cleanup allowance",
                    {"lease_count": len(leases)},
                )
                break
        if cleanup.done():
            if cleanup.cancelled():
                raise asyncio.CancelledError
            error = cleanup.exception()
            if error is not None:
                raise error
        if cancellation_received:
            raise asyncio.CancelledError

    def _lease_cleanup_done(
        self,
        leases: tuple[RecoveryLease, ...],
        task: asyncio.Task[None],
    ) -> None:
        if self._lease_cleanup_tasks.get(leases) is task:
            self._lease_cleanup_tasks.pop(leases, None)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            _log_background(
                logging.ERROR,
                "Recovery lease cleanup failed",
                {
                    "lease_count": len(leases),
                    "error_type": type(error).__name__,
                },
            )

    async def shutdown(self) -> None:
        self._closed = True
        provider_tasks = tuple(self._provider_tasks)
        for task in provider_tasks:
            if not task.done():
                task.cancel()
                self._abandoned_provider_tasks.add(task)

        background_tasks = {
            task
            for task in (
                *provider_tasks,
                *tuple(self._lease_cleanup_tasks.values()),
            )
            if not task.done()
        }
        if not background_tasks:
            return
        _, pending = await asyncio.wait(
            background_tasks,
            timeout=PROVIDER_SHUTDOWN_GRACE_SECONDS,
        )
        if pending:
            _log_background(
                logging.WARNING,
                "Router shutdown grace elapsed with background tasks still running",
                {
                    "provider_task_count": sum(
                        task in self._provider_tasks for task in pending
                    ),
                    "lease_cleanup_task_count": sum(
                        task in self._lease_cleanup_tasks.values() for task in pending
                    ),
                },
            )

    async def _release_leases(self, leases: tuple[RecoveryLease, ...]) -> None:
        for lease in leases:
            await self.runtime_state.release_recovery_lease(lease)

    def _remaining(self, deadline: float) -> float:
        remaining = deadline - self._monotonic()
        if remaining <= 0:
            raise RequestDeadlineExceededError("The chat request exceeded its deadline.")
        return remaining

    def _ensure_before_deadline(self, deadline: float) -> None:
        self._remaining(deadline)

    def _retry_delay(self, retry_index: int) -> float:
        exponential = self.retry_policy.backoff_base_seconds * (2**retry_index)
        jitter = max(0.0, min(1.0, self._random_value()))
        delay = exponential + jitter * self.retry_policy.backoff_jitter_seconds
        return min(delay, self.retry_policy.backoff_max_seconds)

    @classmethod
    def _safe_category(cls, category: str) -> str:
        allowed = {
            "rate_limited",
            "authentication",
            "configuration",
            "invalid_request",
            "timeout",
            "network",
            "transient_server",
            "provider_error",
        }
        return category if category in allowed else "provider_error"

    @classmethod
    def _route_reason(
        cls,
        primary_outcome: tuple[str, str] | None,
        fallback_used: bool,
    ) -> str | None:
        if not fallback_used or primary_outcome is None:
            return None
        outcome, detail = primary_outcome
        if outcome == "failed":
            category = cls._safe_category(detail)
            return f"Fallback selected after a {category} failure."
        reasons = {
            "model_cooldown": "The selected model was cooling down.",
            "provider_cooldown": "The selected provider was cooling down.",
            "model_unavailable": "The selected model was unavailable.",
            "provider_unavailable": "The selected provider was unavailable.",
            "unconfigured": "The selected model was not configured.",
            "quota_exhausted": "The selected model's configured quota is exhausted.",
            "recovery_probe_in_progress": "The selected model was already being checked for recovery.",
            "state_changed_during_admission": "The selected model became unavailable during routing.",
            "state_changed": "The selected model's state changed during routing.",
            "provider_task_capacity": "Provider execution capacity was temporarily exhausted.",
        }
        reason = reasons.get(detail, "The selected model was not eligible.")
        return f"{reason} An eligible fallback was used."

    def _candidates(
        self,
        requested_model_id: str | None,
        task=None,
        *,
        required_context_tokens: int = 0,
        requires_vision: bool = False,
    ) -> list[ModelConfig]:
        available = self.registry.configured_models()
        if requires_vision:
            available = [
                model for model in available
                if {"chat", "vision"}.issubset(
                    {capability.lower() for capability in model.capabilities}
                )
            ]
            if not available:
                raise NoEligibleModelError(
                    "No configured model advertises both chat and vision capabilities. "
                    "Configure a vision-capable model to analyze images."
                )
        if not available:
            raise NoConfiguredProviderError(
                "No configured model provider is available. Configure a model and its provider "
                "credentials in the backend environment."
            )

        if requested_model_id is not None:
            requested = self.registry.get(requested_model_id)
            if requested is None:
                raise NoSuchModelError(f"Unknown model: {requested_model_id}")
            if requires_vision and requested not in available:
                raise NoEligibleModelError(
                    "The selected model does not advertise vision capability. "
                    "Select a vision-capable model to analyze images."
                )
            return [
                requested,
                *(model for model in available if model.id != requested.id),
            ]

        if task is None:
            return available

        if task.task_type is TaskType.IMAGE_GENERATION:
            raise NoEligibleModelError(
                "Image generation requires an image-generation execution adapter."
            )

        ranked = self.model_ranker.rank(
            available,
            task,
            required_context_tokens=required_context_tokens,
        )
        if not ranked:
            raise NoEligibleModelError(
                "No configured chat-compatible model has sufficient context capacity "
                "for this request and its reserved response tokens."
            )
        return ranked
