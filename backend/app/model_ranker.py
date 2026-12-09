"""Deterministic model ranking for classified chat tasks."""

from typing import Any

from app.config import ModelConfig
from app.task_classifier import TaskClassification, TaskType


class ModelRanker:
    """Rank chat-compatible models without making provider calls."""

    @staticmethod
    def estimate_prompt_tokens(messages: list[dict[str, Any]]) -> int:
        """Conservative estimate for text and multimodal messages."""
        character_count = 0
        image_count = 0

        for message in messages:
            character_count += len(str(message.get("role", "")))
            content = message.get("content", "")

            if isinstance(content, str):
                character_count += len(content)
                continue

            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") == "text":
                        character_count += len(str(part.get("text", "")))
                    elif part.get("type") == "image_url":
                        image_count += 1

        text_tokens = (character_count + 2) // 3
        image_tokens = image_count * 2048
        return max(1, text_tokens + image_tokens + 8 * len(messages))

    def rank(
        self,
        models: list[ModelConfig],
        task: TaskClassification,
        *,
        required_context_tokens: int = 0,
    ) -> list[ModelConfig]:
        if task.task_type is TaskType.IMAGE_GENERATION:
            return []

        def score(model: ModelConfig) -> int:
            capabilities = set(model.capabilities)
            specializations = set(model.specializations)

            if "chat" not in capabilities:
                return -100

            if task.task_type.value in specializations:
                return 100

            if task.task_type.value in capabilities:
                return 80

            return 10

        context_eligible = [
            model for model in models
            if model.context_length >= required_context_tokens
            and not model.quota_exhausted
        ]
        indexed = list(enumerate(context_eligible))
        indexed.sort(key=lambda item: (-score(item[1]), item[0]))

        return [
            model
            for _, model in indexed
            if score(model) >= 0
        ]
