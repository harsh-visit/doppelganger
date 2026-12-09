import asyncio

import pytest

from app.config import ModelConfig, ProviderConfig, Settings
from app.providers.base import ProviderConfigurationError, ProviderReply
from app.providers.registry import ProviderAdapterRegistry
from app.registry import ModelRegistry


class CapturingAdapter:
    def __init__(self) -> None:
        self.calls: list[tuple[ProviderConfig, ModelConfig]] = []

    async def complete(self, provider, model, messages):
        self.calls.append((provider, model))
        return ProviderReply("ok")

    async def check_health(self, provider, model):
        return None


def test_multiple_provider_endpoints_share_litellm_adapter(monkeypatch) -> None:
    monkeypatch.setenv("FIRST_KEY", "test-first")
    monkeypatch.setenv("SECOND_KEY", "test-second")
    provider_configs = [
        ProviderConfig(
            id="first-gateway",
            adapter_type="litellm",
            base_url="http://first.example/v1",
            api_key_env="FIRST_KEY",
        ),
        ProviderConfig(
            id="second-gateway",
            adapter_type="litellm",
            base_url="http://second.example/v1",
            api_key_env="SECOND_KEY",
        ),
    ]
    models = [
        ModelConfig(
            id="first/model",
            name="First",
            provider_id="first-gateway",
            provider_model_id="openai/auto",
            context_length=4096,
        ),
        ModelConfig(
            id="second/model",
            name="Second",
            provider_id="second-gateway",
            provider_model_id="openai/auto",
            context_length=4096,
        ),
    ]
    adapter = CapturingAdapter()
    providers = ProviderAdapterRegistry(provider_configs, {"litellm": adapter})
    registry = ModelRegistry(models, providers)

    for model in registry.configured_models():
        asyncio.run(providers.complete(model, [{"role": "user", "content": "Hi"}]))

    assert [provider.id for provider, _ in adapter.calls] == [
        "first-gateway",
        "second-gateway",
    ]
    assert [provider.base_url for provider, _ in adapter.calls] == [
        "http://first.example/v1",
        "http://second.example/v1",
    ]
    assert all(provider.adapter_type == "litellm" for provider, _ in adapter.calls)


def test_legacy_openai_auto_model_configuration_is_normalized(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "http://localhost:3001/v1")
    monkeypatch.setenv("FREELLMAPI_API_KEY", "test-only-key")
    settings = Settings(
        _env_file=None,
        models=[
            {
                "id": "openai/auto",
                "name": "Auto",
                "provider": "openai",
                "context_length": 4096,
                "api_key_env": "FREELLMAPI_API_KEY",
            }
        ],
    )

    assert len(settings.providers) == 1
    assert settings.providers[0] == ProviderConfig(
        id="openai",
        adapter_type="litellm",
        base_url="http://localhost:3001/v1",
        api_key_env="FREELLMAPI_API_KEY",
        enabled=True,
    )
    assert settings.models[0].id == "openai/auto"
    assert settings.models[0].provider_id == "openai"
    assert settings.models[0].provider_model_id == "openai/auto"
    providers = ProviderAdapterRegistry(settings.providers, {"litellm": CapturingAdapter()})
    assert providers.configured("openai") is True


def test_missing_provider_credentials_block_adapter_call(monkeypatch) -> None:
    monkeypatch.delenv("MISSING_PROVIDER_KEY", raising=False)
    adapter = CapturingAdapter()
    providers = ProviderAdapterRegistry(
        [
            ProviderConfig(
                id="private-gateway",
                adapter_type="litellm",
                base_url="http://gateway.example/v1",
                api_key_env="MISSING_PROVIDER_KEY",
            )
        ],
        {"litellm": adapter},
    )
    model = ModelConfig(
        id="private-gateway/model",
        name="Private model",
        provider_id="private-gateway",
        provider_model_id="openai/model",
        context_length=4096,
    )
    registry = ModelRegistry([model], providers)

    assert registry.configured_models() == []
    with pytest.raises(ProviderConfigurationError, match="credentials are not configured"):
        asyncio.run(providers.complete(model, [{"role": "user", "content": "Hi"}]))
    assert adapter.calls == []
