import asyncio
import logging
import os
import queue
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from threading import Condition, Lock, Thread
from typing import Protocol
from uuid import UUID, uuid4

from app.providers.base import ProviderReply, UsageSource

logger = logging.getLogger(__name__)
_WORKER_INSTANCE_TOKEN = uuid4()
_WORKER_INSTANCE_ID = f"{os.getpid()}-{_WORKER_INSTANCE_TOKEN}"
_SAFE_IDENTIFIER = re.compile(r"[A-Za-z0-9_.:/-]{1,128}\Z")
_LOG_QUEUE_CAPACITY = 1024
_LOG_WORKER_IDLE_TIMEOUT_SECONDS = 1.0
_ACTIVE_REQUEST_IDS: set[UUID] = set()
_ACTIVE_REQUEST_LOCK = Lock()


class RequestOutcome(StrEnum):
    SUCCEEDED = "succeeded"
    PROVIDER_FAILED = "provider_failed"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    CAPACITY_REJECTED = "capacity_rejected"
    PERSISTENCE_FAILED = "persistence_failed"
    CANCELLED = "cancelled"
    ROUTING_FAILED = "routing_failed"


class AttemptOutcome(StrEnum):
    SUCCEEDED = "succeeded"
    PROVIDER_FAILED = "provider_failed"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    CANCELLED = "cancelled"
    LATE_COMPLETED = "late_completed"
    LATE_FAILED = "late_failed"


@dataclass(frozen=True, slots=True)
class ChatRequestContext:
    request_id: UUID
    worker_instance_id: str
    started_at: datetime
    started_monotonic: float
    requested_model_id: str | None
    user_id: UUID | None = None
    tenant_id: UUID | None = None


@dataclass(frozen=True, slots=True)
class ProviderAttemptContext:
    attempt_id: UUID
    request_id: UUID
    worker_instance_id: str
    provider_id: str
    model_id: str
    candidate_ordinal: int
    candidate_type: str
    attempt_ordinal: int
    retry_ordinal: int
    user_id: UUID | None = None
    tenant_id: UUID | None = None


@dataclass(frozen=True, slots=True)
class ChatRequestEvent:
    request_id: UUID
    worker_instance_id: str
    outcome: RequestOutcome
    started_at: datetime
    ended_at: datetime
    duration_ms: float
    requested_model_id: str | None
    requested_provider_id: str | None
    final_model_id: str | None
    final_provider_id: str | None
    fallback_used: bool
    error_category: str | None
    status_code: int | None
    user_id: UUID | None = None
    tenant_id: UUID | None = None


@dataclass(frozen=True, slots=True)
class ProviderAttemptEvent:
    attempt_id: UUID
    request_id: UUID
    worker_instance_id: str
    provider_id: str
    model_id: str
    candidate_ordinal: int
    candidate_type: str
    attempt_ordinal: int
    retry_ordinal: int
    outcome: AttemptOutcome
    started_at: datetime
    ended_at: datetime
    duration_ms: float
    error_category: str | None = None
    status_code: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    usage_source: UsageSource | None = None
    user_id: UUID | None = None
    tenant_id: UUID | None = None


class InstrumentationRecorder(Protocol):
    def record_request(self, event: ChatRequestEvent) -> None: ...

    def record_attempt(self, event: ProviderAttemptEvent) -> None: ...


@dataclass(frozen=True, slots=True)
class _BackgroundLogEvent:
    level: int
    message: str
    extra: dict[str, object]
    logger_name: str


class _BackgroundLogQueue:
    def __init__(self) -> None:
        self._queue: queue.Queue[_BackgroundLogEvent] = queue.Queue(
            maxsize=_LOG_QUEUE_CAPACITY
        )
        self._condition = Condition()
        self._pending = 0
        self._thread: Thread | None = None

    def enqueue(self, event: _BackgroundLogEvent) -> bool:
        with self._condition:
            if self._thread is None:
                thread = Thread(
                    target=self._run,
                    name="instrumentation-log-writer",
                    daemon=True,
                )
                try:
                    thread.start()
                except BaseException:  # noqa: BLE001
                    return False
                self._thread = thread
            try:
                self._queue.put_nowait(event)
            except queue.Full:
                return False
            self._pending += 1
        return True

    def flush(self, timeout: float) -> bool:
        deadline = time.monotonic() + max(timeout, 0.0)
        with self._condition:
            while self._pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
        return True

    def _run(self) -> None:
        while True:
            try:
                event = self._queue.get(timeout=_LOG_WORKER_IDLE_TIMEOUT_SECONDS)
            except queue.Empty:
                with self._condition:
                    if self._queue.empty():
                        self._thread = None
                        return
                continue
            try:
                self._emit(event)
            finally:
                with self._condition:
                    self._pending -= 1
                    self._condition.notify_all()

    @staticmethod
    def _emit(event: _BackgroundLogEvent) -> None:
        try:
            logging.getLogger(event.logger_name).log(
                event.level,
                event.message,
                extra=event.extra,
            )
        except BaseException:  # noqa: BLE001
            return


_BACKGROUND_LOGS = _BackgroundLogQueue()


def enqueue_instrumentation_log(
    level: int,
    message: str,
    extra: dict[str, object],
    *,
    logger_name: str | None = None,
) -> bool:
    return _BACKGROUND_LOGS.enqueue(
        _BackgroundLogEvent(
            level,
            message,
            extra,
            logger_name or logger.name,
        )
    )


def flush_instrumentation_logs(timeout: float) -> bool:
    return _BACKGROUND_LOGS.flush(timeout)


def log_diagnostic_safely(
    message: str,
    *,
    event_type: str,
    error_type: str,
) -> None:
    enqueue_instrumentation_log(
        logging.WARNING,
        message,
        {"event_type": event_type, "error_type": error_type},
    )


def current_worker_instance_id() -> str:
    return _WORKER_INSTANCE_ID


def register_active_request(request_id: UUID) -> None:
    with _ACTIVE_REQUEST_LOCK:
        _ACTIVE_REQUEST_IDS.add(request_id)


def unregister_active_request(request_id: UUID) -> None:
    with _ACTIVE_REQUEST_LOCK:
        _ACTIVE_REQUEST_IDS.discard(request_id)


def active_request_ids() -> frozenset[UUID]:
    with _ACTIVE_REQUEST_LOCK:
        return frozenset(_ACTIVE_REQUEST_IDS)


class LoggingInstrumentationRecorder:
    def record_request(self, event: ChatRequestEvent) -> None:
        enqueue_instrumentation_log(
            logging.INFO,
            "Chat request completed",
            {
                "event_type": "chat_request",
                "request_id": str(event.request_id),
                "worker_instance_id": event.worker_instance_id,
                "outcome": event.outcome.value,
                "started_at": event.started_at.isoformat(),
                "ended_at": event.ended_at.isoformat(),
                "duration_ms": event.duration_ms,
                "requested_model_id": event.requested_model_id,
                "requested_provider_id": event.requested_provider_id,
                "final_model_id": event.final_model_id,
                "final_provider_id": event.final_provider_id,
                "fallback_used": event.fallback_used,
                "error_category": event.error_category,
                "status_code": event.status_code,
            },
        )

    def record_attempt(self, event: ProviderAttemptEvent) -> None:
        enqueue_instrumentation_log(
            logging.INFO,
            "Provider attempt completed",
            {
                "event_type": "provider_attempt",
                "request_id": str(event.request_id),
                "worker_instance_id": event.worker_instance_id,
                "attempt_id": str(event.attempt_id),
                "provider": event.provider_id,
                "model_id": event.model_id,
                "candidate_ordinal": event.candidate_ordinal,
                "candidate_type": event.candidate_type,
                "attempt": event.attempt_ordinal,
                "retry_ordinal": event.retry_ordinal,
                "outcome": event.outcome.value,
                "started_at": event.started_at.isoformat(),
                "ended_at": event.ended_at.isoformat(),
                "duration_ms": event.duration_ms,
                "error_category": event.error_category,
                "status_code": event.status_code,
                "prompt_tokens": event.prompt_tokens,
                "completion_tokens": event.completion_tokens,
                "total_tokens": event.total_tokens,
                "usage_source": (
                    event.usage_source.value if event.usage_source is not None else None
                ),
            },
        )

    def flush(self, timeout: float) -> bool:
        return _BACKGROUND_LOGS.flush(timeout)

    def close(self, timeout: float) -> bool:
        return self.flush(timeout)


class CompositeInstrumentationRecorder:
    def __init__(self, *recorders: InstrumentationRecorder) -> None:
        self._recorders = recorders

    def record_request(self, event: ChatRequestEvent) -> None:
        for recorder in self._recorders:
            try:
                recorder.record_request(event)
            except asyncio.CancelledError as error:
                _log_recorder_failure("request", error)
            except Exception as error:  # noqa: BLE001
                _log_recorder_failure("request", error)

    def record_attempt(self, event: ProviderAttemptEvent) -> None:
        for recorder in self._recorders:
            try:
                recorder.record_attempt(event)
            except asyncio.CancelledError as error:
                _log_recorder_failure("attempt", error)
            except Exception as error:  # noqa: BLE001
                _log_recorder_failure("attempt", error)

    def flush(self, timeout: float) -> bool:
        deadline = time.monotonic() + max(timeout, 0.0)
        succeeded = True
        for recorder in reversed(self._recorders):
            flush = getattr(recorder, "flush", None)
            if flush is not None:
                try:
                    remaining = max(0.0, deadline - time.monotonic())
                    succeeded = bool(flush(remaining)) and succeeded
                except Exception as error:  # noqa: BLE001
                    _log_recorder_failure("flush", error)
                    succeeded = False
        return succeeded

    def close(self, timeout: float) -> bool:
        deadline = time.monotonic() + max(timeout, 0.0)
        succeeded = True
        for recorder in reversed(self._recorders):
            close = getattr(recorder, "close", None)
            if close is not None:
                try:
                    remaining = max(0.0, deadline - time.monotonic())
                    succeeded = bool(close(remaining)) and succeeded
                except Exception as error:  # noqa: BLE001
                    _log_recorder_failure("shutdown", error)
                    succeeded = False
        return succeeded


def create_request_context(
    requested_model_id: str | None,
    *,
    user_id: UUID | None = None,
    tenant_id: UUID | None = None,
) -> ChatRequestContext:
    return ChatRequestContext(
        request_id=uuid4(),
        worker_instance_id=current_worker_instance_id(),
        started_at=datetime.now(UTC),
        started_monotonic=time.monotonic(),
        requested_model_id=safe_identifier(requested_model_id),
        user_id=user_id,
        tenant_id=tenant_id,
    )


def create_attempt_context(
    request: ChatRequestContext,
    *,
    provider_id: str,
    model_id: str,
    candidate_ordinal: int,
    candidate_type: str,
    attempt_ordinal: int,
    retry_ordinal: int,
) -> ProviderAttemptContext:
    return ProviderAttemptContext(
        attempt_id=uuid4(),
        request_id=request.request_id,
        worker_instance_id=request.worker_instance_id,
        provider_id=safe_identifier(provider_id) or "unknown",
        model_id=safe_identifier(model_id) or "unknown",
        candidate_ordinal=candidate_ordinal,
        candidate_type=candidate_type,
        attempt_ordinal=attempt_ordinal,
        retry_ordinal=retry_ordinal,
        user_id=request.user_id,
        tenant_id=request.tenant_id,
    )


def safe_identifier(value: str | None) -> str | None:
    if value is None or _SAFE_IDENTIFIER.fullmatch(value) is None:
        return None
    return value


def safe_error_category(category: str | None) -> str:
    allowed = {
        "authentication",
        "capacity",
        "configuration",
        "deadline_exceeded",
        "invalid_request",
        "internal_error",
        "model_not_found",
        "network",
        "no_eligible_model",
        "not_found",
        "persistence_error",
        "provider_error",
        "rate_limited",
        "router_shutdown",
        "timeout",
        "transient_server",
    }
    return category if category in allowed else "provider_error"


def usage_fields(
    reply: ProviderReply | None,
) -> tuple[int | None, int | None, int | None, UsageSource | None]:
    usage = reply.usage if isinstance(reply, ProviderReply) else None
    if usage is None:
        return None, None, None, None
    return (
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.total_tokens,
        usage.usage_source,
    )


def record_request_safely(
    recorder: InstrumentationRecorder,
    event: ChatRequestEvent,
) -> None:
    try:
        recorder.record_request(event)
    except asyncio.CancelledError as error:
        _log_recorder_failure("request", error)
    except Exception as error:  # noqa: BLE001
        _log_recorder_failure("request", error)


def record_attempt_safely(
    recorder: InstrumentationRecorder,
    event: ProviderAttemptEvent,
) -> None:
    try:
        recorder.record_attempt(event)
    except asyncio.CancelledError as error:
        _log_recorder_failure("attempt", error)
    except Exception as error:  # noqa: BLE001
        _log_recorder_failure("attempt", error)


def log_request_context_initialization_failure_safely(error: BaseException) -> None:
    _log_instrumentation_failure(
        "Chat request context initialization failed",
        "chat_request_context_initialization_failure",
        error,
    )


def log_request_event_failure_safely(error: BaseException) -> None:
    _log_instrumentation_failure(
        "Chat request instrumentation failed",
        "chat_request_instrumentation_failure",
        error,
    )


def log_instrumentation_shutdown_failure_safely(error_type: str) -> None:
    log_diagnostic_safely(
        "Instrumentation recorder shutdown failed",
        event_type="instrumentation_shutdown_failure",
        error_type=error_type,
    )


def _log_instrumentation_failure(
    message: str,
    event_type: str,
    error: BaseException,
) -> None:
    log_diagnostic_safely(
        message,
        event_type=event_type,
        error_type=type(error).__name__,
    )


def _log_recorder_failure(event_kind: str, error: BaseException) -> None:
    log_diagnostic_safely(
        "Instrumentation recorder failed",
        event_type=f"{event_kind}_instrumentation_failure",
        error_type=type(error).__name__,
    )
