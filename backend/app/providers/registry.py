import os
from collections.abc import Iterable, Mapping

from app.config import ModelConfig, ProviderConfig
from app.providers.base import (
    Provider,
    ProviderAdapter,
    ProviderConfigurationError,
    ProviderReply,
)


class ProviderAdapterRegistry(Provider):
    def __init__(
        self,
        providers: Iterable[ProviderConfig],
        adapters: Mapping[str, ProviderAdapter],
    ) -> None:
        provider_list = list(providers)
        self._providers = {provider.id: provider for provider in provider_list}
        if len(self._providers) != len(provider_list):
            raise ValueError("Provider IDs must be unique.")
        self._adapters = dict(adapters)
        for provider in provider_list:
            if provider.adapter_type not in self._adapters:
                raise ValueError(
                    f"No adapter is registered for type '{provider.adapter_type}'."
                )

    def all(self) -> list[ProviderConfig]:
        return list(self._providers.values())

    def get(self, provider_id: str) -> ProviderConfig | None:
        return self._providers.get(provider_id)

    def configured(self, provider_id: str) -> bool:
        provider = self.get(provider_id)
        if provider is None or not provider.enabled:
            return False
        return provider.api_key_env is None or bool(os.getenv(provider.api_key_env))

    async def complete(self, model: ModelConfig, messages: list[dict[str, str]]) -> ProviderReply:
        provider, adapter = self._resolve(model)
        return await adapter.complete(provider, model, messages)

    async def check_health(self, model: ModelConfig) -> None:
        provider, adapter = self._resolve(model)
        await adapter.check_health(provider, model)

    def _resolve(self, model: ModelConfig) -> tuple[ProviderConfig, ProviderAdapter]:
        provider = self.get(model.provider_id)
        if provider is None:
            raise ProviderConfigurationError("The model references an unknown provider.")
        if not provider.enabled:
            raise ProviderConfigurationError("The configured provider is disabled.")
        if provider.api_key_env and not os.getenv(provider.api_key_env):
            raise ProviderConfigurationError("Provider credentials are not configured.")
        return provider, self._adapters[provider.adapter_type]
