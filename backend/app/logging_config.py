import json
import logging
from datetime import UTC, datetime


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in (
            "event_type",
            "request_id",
            "worker_instance_id",
            "attempt_id",
            "model_id",
            "provider",
            "requested_model_id",
            "requested_provider_id",
            "final_model_id",
            "final_provider_id",
            "candidate_ordinal",
            "candidate_type",
            "path",
            "error_type",
            "error_category",
            "status_code",
            "attempt",
            "retry_ordinal",
            "fallback_available",
            "fallback_used",
            "outcome",
            "started_at",
            "ended_at",
            "duration_ms",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "usage_source",
        ):
            value = getattr(record, field, None)
            if value is not None:
                if field in (
                    "status_code",
                    "attempt",
                    "retry_ordinal",
                    "candidate_ordinal",
                    "duration_ms",
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                    "fallback_available",
                    "fallback_used",
                ) and isinstance(value, (int, float, bool)):
                    entry[field] = value
                else:
                    entry[field] = str(value)
        if record.exc_info:
            entry["exception_type"] = record.exc_info[0].__name__
        return json.dumps(entry, ensure_ascii=True)


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler])
