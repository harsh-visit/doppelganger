"""Deterministic task-intent classification for automatic model routing."""

from dataclasses import dataclass
from enum import StrEnum
import re


class TaskType(StrEnum):
    CODING = "coding"
    IMAGE_GENERATION = "image_generation"
    RESEARCH = "research"
    WRITING = "writing"
    REASONING = "reasoning"
    GENERAL = "general"


@dataclass(frozen=True, slots=True)
class TaskClassification:
    task_type: TaskType
    confidence: float
    reason: str


_RULES = (
    (
        TaskType.IMAGE_GENERATION,
        0.95,
        r"\b(generate|create|draw|render|design)\b.{0,50}\b(image|picture|illustration|artwork|logo)\b",
    ),
    (
        TaskType.CODING,
        0.90,
        r"\b(debug|debugging|refactor|implement|compile|program|code|python|javascript|typescript|api|function|class|sql|terminal|bug|stack trace)\b",
    ),
    (
        TaskType.WRITING,
        0.90,
        r"\b(draft|rewrite|proofread|polish|compose|write|email|resume|cover letter|caption|blog post|documentation)\b",
    ),
    (
        TaskType.RESEARCH,
        0.85,
        r"\b(research|investigate|compare|sources|citations|latest|current developments|market analysis|find information)\b",
    ),
    (
        TaskType.REASONING,
        0.85,
        r"\b(prove|derive|solve|calculate|reason|logic|mathematical|step by step|analyze|analyse)\b",
    ),
)


class TaskClassifier:
    """Classify user intent without making external model calls."""

    def classify(self, message: str) -> TaskClassification:
        normalized = message.strip().lower()

        if not normalized:
            return TaskClassification(
                TaskType.GENERAL, 0.0, "Empty message; using general routing."
            )

        for task_type, confidence, pattern in _RULES:
            if re.search(pattern, normalized):
                return TaskClassification(
                    task_type,
                    confidence,
                    f"Matched deterministic {task_type.value} intent rules.",
                )

        return TaskClassification(
            TaskType.GENERAL,
            0.50,
            "No strong task-specific intent detected; using general routing.",
        )
