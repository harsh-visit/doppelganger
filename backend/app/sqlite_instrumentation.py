import queue
import time
from threading import Condition, Thread
from typing import TypeAlias

from app.database import Database
from app.instrumentation import (
    ChatRequestEvent,
    ProviderAttemptEvent,
    log_diagnostic_safely,
)

_QUEUE_CAPACITY = 1024
_IDLE_TIMEOUT_SECONDS = 1.0


class _StopSignal:
    pass


_STOP = _StopSignal()
_QueueItem: TypeAlias = ChatRequestEvent | ProviderAttemptEvent | _StopSignal


class SQLiteInstrumentationRecorder:
    def __init__(
        self,
        database: Database,
    ) -> None:
        self._database = database
        self._queue: queue.Queue[_QueueItem] = queue.Queue(maxsize=_QUEUE_CAPACITY)
        self._condition = Condition()
        self._pending = 0
        self._closing = False
        self._stop_sent = False
        self._thread: Thread | None = None

    def record_request(self, event: ChatRequestEvent) -> None:
        self._enqueue(event)

    def record_attempt(self, event: ProviderAttemptEvent) -> None:
        self._enqueue(event)

    def flush(self, timeout: float) -> bool:
        deadline = time.monotonic() + max(timeout, 0.0)
        with self._condition:
            while self._pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
        return True

    def close(self, timeout: float) -> bool:
        deadline = time.monotonic() + max(timeout, 0.0)
        with self._condition:
            self._closing = True
            thread = self._thread
            if thread is None:
                return True
            if not self._stop_sent:
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    self._queue.put(_STOP, timeout=remaining)
                except queue.Full:
                    _log_writer_failure("shutdown_timeout")
                    return False
                self._stop_sent = True

        thread.join(max(0.0, deadline - time.monotonic()))
        if thread.is_alive():
            _log_writer_failure("shutdown_timeout")
            return False
        return True

    def _enqueue(self, event: ChatRequestEvent | ProviderAttemptEvent) -> None:
        with self._condition:
            if self._closing:
                _log_writer_failure("recorder_closed")
                return
            if self._thread is None:
                thread = Thread(
                    target=self._run,
                    name="sqlite-instrumentation-writer",
                    daemon=True,
                )
                thread.start()
                self._thread = thread
            try:
                self._queue.put_nowait(event)
            except queue.Full:
                _log_writer_failure("queue_full")
                return
            self._pending += 1

    def _run(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=_IDLE_TIMEOUT_SECONDS)
            except queue.Empty:
                with self._condition:
                    if self._queue.empty():
                        self._thread = None
                        return
                continue
            try:
                if item is _STOP:
                    return
                if isinstance(item, ChatRequestEvent):
                    self._database.record_request_event(item)
                elif isinstance(item, ProviderAttemptEvent):
                    self._database.record_attempt_event(item)
                else:
                    _log_writer_failure("invalid_queue_item")
            except BaseException as error:  # noqa: BLE001
                _log_writer_failure(type(error).__name__)
            finally:
                if item is not _STOP:
                    with self._condition:
                        self._pending -= 1
                        self._condition.notify_all()


def _log_writer_failure(error_type: str) -> None:
    log_diagnostic_safely(
        "SQLite instrumentation persistence failed",
        event_type="sqlite_instrumentation_failure",
        error_type=error_type,
    )
