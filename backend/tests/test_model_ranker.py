from app.config import ModelConfig
from app.model_ranker import ModelRanker
from app.task_classifier import TaskClassification, TaskType


def make_model(model_id, capabilities, specializations=None):
    return ModelConfig(
        id=model_id,
        name=model_id,
        provider_id="provider",
        provider_model_id=model_id,
        capabilities=capabilities,
        specializations=specializations or [],
        context_length=4096,
    )


def test_specialized_model_ranks_before_general_chat():
    general = make_model("general", ["chat"])
    coding = make_model("coding", ["chat"], ["coding"])

    task = TaskClassification(TaskType.CODING, 0.9, "test")
    ranked = ModelRanker().rank([general, coding], task)

    assert [model.id for model in ranked] == ["coding", "general"]


def test_general_chat_is_fallback_for_research():
    general = make_model("general", ["chat"])
    task = TaskClassification(TaskType.RESEARCH, 0.9, "test")

    assert [m.id for m in ModelRanker().rank([general], task)] == ["general"]


def test_image_generation_is_not_sent_to_chat_models():
    chat = make_model("chat", ["chat"])
    image = make_model("image", ["image_generation"])

    task = TaskClassification(TaskType.IMAGE_GENERATION, 0.95, "test")

    assert ModelRanker().rank([chat, image], task) == []


def test_unrelated_capability_is_not_selected():
    model = make_model("audio", ["audio"])
    task = TaskClassification(TaskType.CODING, 0.9, "test")

    assert ModelRanker().rank([model], task) == []


def test_models_without_enough_context_are_excluded():
    small = make_model("small", ["chat"])
    large = make_model("large", ["chat"])
    large.context_length = 8192
    task = TaskClassification(TaskType.GENERAL, 0.5, "test")
    ranked = ModelRanker().rank(
        [small, large], task, required_context_tokens=5000
    )
    assert [model.id for model in ranked] == ["large"]


def test_equal_scores_preserve_configuration_order():
    first = make_model("first", ["chat"])
    second = make_model("second", ["chat"])
    task = TaskClassification(TaskType.GENERAL, 0.5, "test")

    assert [m.id for m in ModelRanker().rank([first, second], task)] == [
        "first", "second"
    ]
