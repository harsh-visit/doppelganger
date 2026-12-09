import pytest

from app.task_classifier import TaskClassifier, TaskType


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Debug this Python function", TaskType.CODING),
        ("Generate an image of a futuristic city", TaskType.IMAGE_GENERATION),
        ("Research the latest AI developments", TaskType.RESEARCH),
        ("Draft an email to my manager", TaskType.WRITING),
        ("Solve this mathematical problem step by step", TaskType.REASONING),
        ("Hello, how are you?", TaskType.GENERAL),
    ],
)
def test_classifies_common_task_intents(message, expected):
    result = TaskClassifier().classify(message)

    assert result.task_type is expected
    assert 0.0 <= result.confidence <= 1.0
    assert result.reason


def test_empty_message_uses_general_fallback():
    result = TaskClassifier().classify("   ")

    assert result.task_type is TaskType.GENERAL
    assert result.confidence == 0.0


def test_classifier_does_not_require_provider_calls():
    classifier = TaskClassifier()

    first = classifier.classify("Debug this Python function")
    second = classifier.classify("Debug this Python function")

    assert first == second
