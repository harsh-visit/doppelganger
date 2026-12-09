import logging
import time
from threading import Event, get_ident

from app import instrumentation


def test_background_logging_is_nonblocking_and_drops_when_full(monkeypatch) -> None:
    monkeypatch.setattr(instrumentation, "_LOG_QUEUE_CAPACITY", 1)
    worker_queue = instrumentation._BackgroundLogQueue()
    worker_started = Event()
    release_worker = Event()
    logging_thread_ids: list[int] = []

    def blocked_log(*args, **kwargs) -> None:
        logging_thread_ids.append(get_ident())
        worker_started.set()
        release_worker.wait(2.0)

    monkeypatch.setattr(instrumentation.logger, "log", blocked_log)
    event = instrumentation._BackgroundLogEvent(
        logging.INFO,
        "test event",
        {"event_type": "test"},
        instrumentation.logger.name,
    )
    try:
        assert worker_queue.enqueue(event)
        assert worker_started.wait(1.0)
        worker_thread = worker_queue._thread
        assert worker_queue.enqueue(event)

        started = time.monotonic()
        assert not worker_queue.enqueue(event)
        assert time.monotonic() - started < 0.1
        assert worker_queue._thread is worker_thread
        assert logging_thread_ids[0] != get_ident()
    finally:
        release_worker.set()

    assert worker_queue.flush(2.0)
