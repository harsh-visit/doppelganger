from collections.abc import Iterable

from app.config import ModelConfig
from app.providers.registry import ProviderAdapterRegistry


class ModelRegistry:
    def __init__(
        self,
        models: Iterable[ModelConfig],
        providers: ProviderAdapterRegistry,
    ) -> None:
        model_list = list(models)
        self._models = {model.id: model for model in model_list}
        if len(self._models) != len(model_list):
            raise ValueError("Model IDs must be unique.")
        self.providers = providers
        for model in model_list:
            if self.providers.get(model.provider_id) is None:
                raise ValueError(f"Model '{model.id}' references an unknown provider.")

    def all(self) -> list[ModelConfig]:
        return list(self._models.values())

    def get(self, model_id: str) -> ModelConfig | None:
        return self._models.get(model_id)

    def configured(self, model: ModelConfig) -> bool:
        return self.providers.configured(model.provider_id)

    def configured_models(self) -> list[ModelConfig]:
        return [model for model in self.all() if self.configured(model)]

    def provider_statuses(self) -> list[tuple[str, bool, list[ModelConfig]]]:
        models_by_provider: dict[str, list[ModelConfig]] = {}
        for model in self.all():
            models_by_provider.setdefault(model.provider_id, []).append(model)
        return [
            (
                provider.id,
                self.providers.configured(provider.id),
                models_by_provider.get(provider.id, []),
            )
            for provider in self.providers.all()
        ]
