import asyncio
from decimal import Decimal
from types import SimpleNamespace

import httpx
import litellm
import pytest

from app.config import ModelConfig, ProviderConfig
from app.providers.base import (
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderInvalidRequestError,
    ProviderRateLimitError,
    ProviderReportedCost,
    ProviderTimeoutError,
    ProviderTransientError,
    ProviderUsage,
    UsageSource,
)
from app.providers.litellm_provider import LiteLLMProvider
from app.providers.registry import ProviderAdapterRegistry


def _provider_config() -> ProviderConfig:
    return ProviderConfig(
        id="freellmapi",
        adapter_type="litellm",
        base_url="http://localhost:3001/v1",
        api_key_env="FREELLMAPI_API_KEY",
    )


def _model_config() -> ModelConfig:
    return ModelConfig(
        id="freellmapi/auto",
        name="FreeLLMAPI auto",
        provider_id="freellmapi",
        provider_model_id="openai/auto",
        context_length=4096,
    )


def _completion_result(usage=None, *, include_usage: bool = True):
    result = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))]
    )
    if include_usage:
        result.usage = usage
    return result


def test_litellm_uses_provider_endpoint_and_key_reference(monkeypatch) -> None:
    monkeypatch.setenv("FREELLMAPI_API_KEY", "test-only-key")
    captured: dict[str, object] = {}

    async def fake_acompletion(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    reply = asyncio.run(
        LiteLLMProvider().complete(
            _provider_config(),
            _model_config(),
            [{"role": "user", "content": "Hi"}],
        )
    )

    assert reply.content == "ok"
    assert reply.usage is None
    assert captured["api_base"] == "http://localhost:3001/v1"
    assert captured["api_key"] == "test-only-key"
    assert captured["model"] == "openai/auto"


def test_litellm_extracts_complete_usage_without_inventing_provenance(monkeypatch) -> None:
    monkeypatch.setenv("FREELLMAPI_API_KEY", "test-only-key")

    async def fake_acompletion(**kwargs):
        return _completion_result(
            SimpleNamespace(
                prompt_tokens=11,
                completion_tokens=7,
                total_tokens=18,
                cost=0.125,
            )
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    reply = asyncio.run(
        LiteLLMProvider().complete(
            _provider_config(),
            _model_config(),
            [{"role": "user", "content": "Hi"}],
        )
    )

    assert reply.content == "answer"
    assert reply.usage == ProviderUsage(
        prompt_tokens=11,
        completion_tokens=7,
        total_tokens=18,
        usage_source=UsageSource.UNKNOWN,
    )
    assert reply.usage.provider_reported_cost is None


def test_litellm_extracts_partial_usage_without_filling_missing_counts(monkeypatch) -> None:
    monkeypatch.setenv("FREELLMAPI_API_KEY", "test-only-key")

    async def fake_acompletion(**kwargs):
        return _completion_result({"prompt_tokens": 11})

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    reply = asyncio.run(
        LiteLLMProvider().complete(
            _provider_config(),
            _model_config(),
            [{"role": "user", "content": "Hi"}],
        )
    )

    assert reply.usage is not None
    assert reply.usage.prompt_tokens == 11
    assert reply.usage.completion_tokens is None
    assert reply.usage.total_tokens is None


def test_litellm_missing_usage_remains_none(monkeypatch) -> None:
    monkeypatch.setenv("FREELLMAPI_API_KEY", "test-only-key")

    async def fake_acompletion(**kwargs):
        return _completion_result(include_usage=False)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    reply = asyncio.run(
        LiteLLMProvider().complete(
            _provider_config(),
            _model_config(),
            [{"role": "user", "content": "Hi"}],
        )
    )

    assert reply.content == "answer"
    assert reply.usage is None


@pytest.mark.parametrize(
    "usage",
    [
        {},
        {"cost": 0.125},
    ],
    ids=["empty-mapping", "cost-only"],
)
def test_litellm_empty_token_usage_returns_none_and_preserves_content(
    usage,
    monkeypatch,
) -> None:
    monkeypatch.setenv("FREELLMAPI_API_KEY", "test-only-key")

    async def fake_acompletion(**kwargs):
        return _completion_result(usage)

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    reply = asyncio.run(
        LiteLLMProvider().complete(
            _provider_config(),
            _model_config(),
            [{"role": "user", "content": "Hi"}],
        )
    )

    assert reply.content == "answer"
    assert reply.usage is None


def test_litellm_mixed_usage_preserves_only_valid_counts(monkeypatch) -> None:
    monkeypatch.setenv("FREELLMAPI_API_KEY", "test-only-key")

    async def fake_acompletion(**kwargs):
        return _completion_result(
            {
                "prompt_tokens": 11,
                "completion_tokens": -1,
                "total_tokens": True,
            }
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    reply = asyncio.run(
        LiteLLMProvider().complete(
            _provider_config(),
            _model_config(),
            [{"role": "user", "content": "Hi"}],
        )
    )

    assert reply.content == "answer"
    assert reply.usage == ProviderUsage(
        prompt_tokens=11,
        completion_tokens=None,
        total_tokens=None,
        usage_source=UsageSource.UNKNOWN,
    )


def test_litellm_problematic_usage_attributes_do_not_break_response(monkeypatch) -> None:
    monkeypatch.setenv("FREELLMAPI_API_KEY", "test-only-key")

    class ProblematicUsage:
        @property
        def prompt_tokens(self):
            raise RuntimeError("malformed usage metadata")

        @property
        def completion_tokens(self):
            raise RuntimeError("malformed usage metadata")

        @property
        def total_tokens(self):
            raise RuntimeError("malformed usage metadata")

    async def fake_acompletion(**kwargs):
        return _completion_result(ProblematicUsage())

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    reply = asyncio.run(
        LiteLLMProvider().complete(
            _provider_config(),
            _model_config(),
            [{"role": "user", "content": "Hi"}],
        )
    )

    assert reply.content == "answer"
    assert reply.usage is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("prompt_tokens", "11"),
        ("completion_tokens", 2.5),
        ("total_tokens", -1),
        ("prompt_tokens", True),
        ("completion_tokens", float("nan")),
        ("total_tokens", float("inf")),
        ("prompt_tokens", float("-inf")),
    ],
)
def test_litellm_ignores_invalid_token_counts(field, value, monkeypatch) -> None:
    monkeypatch.setenv("FREELLMAPI_API_KEY", "test-only-key")

    async def fake_acompletion(**kwargs):
        return _completion_result({field: value})

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    reply = asyncio.run(
        LiteLLMProvider().complete(
            _provider_config(),
            _model_config(),
            [{"role": "user", "content": "Hi"}],
        )
    )

    assert reply.content == "answer"
    assert reply.usage is None


def test_litellm_ignores_unexpected_usage_structure(monkeypatch) -> None:
    monkeypatch.setenv("FREELLMAPI_API_KEY", "test-only-key")

    async def fake_acompletion(**kwargs):
        return _completion_result("not-a-usage-object")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    reply = asyncio.run(
        LiteLLMProvider().complete(
            _provider_config(),
            _model_config(),
            [{"role": "user", "content": "Hi"}],
        )
    )

    assert reply.content == "answer"
    assert reply.usage is None


@pytest.mark.parametrize(
    "invalid_count",
    ["11", -1, True, 2.0, float("nan"), float("inf"), float("-inf")],
)
def test_provider_usage_rejects_invalid_counts(invalid_count) -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        ProviderUsage(prompt_tokens=invalid_count)


def test_provider_usage_can_represent_explicit_provider_cost() -> None:
    cost = ProviderReportedCost(
        Decimal("0.125"),
        "USD",
        UsageSource.UPSTREAM_REPORTED,
    )
    upstream_usage = ProviderUsage(
        prompt_tokens=11,
        usage_source=UsageSource.UPSTREAM_REPORTED,
        provider_reported_cost=cost,
    )
    gateway_usage = ProviderUsage(
        completion_tokens=7,
        usage_source=UsageSource.GATEWAY_REPORTED,
    )

    assert upstream_usage.usage_source is UsageSource.UPSTREAM_REPORTED
    assert upstream_usage.provider_reported_cost == cost
    assert gateway_usage.usage_source is UsageSource.GATEWAY_REPORTED


@pytest.mark.parametrize(
    ("amount", "currency", "source", "exception"),
    [
        (Decimal("-0.01"), "USD", UsageSource.UPSTREAM_REPORTED, ValueError),
        (Decimal("NaN"), "USD", UsageSource.UPSTREAM_REPORTED, ValueError),
        (Decimal("Infinity"), "USD", UsageSource.UPSTREAM_REPORTED, ValueError),
        (Decimal("0.01"), "", UsageSource.UPSTREAM_REPORTED, ValueError),
        (Decimal("0.01"), "US", UsageSource.UPSTREAM_REPORTED, ValueError),
        (Decimal("0.01"), "usd", UsageSource.UPSTREAM_REPORTED, ValueError),
        (Decimal("0.01"), "USD", UsageSource.GATEWAY_REPORTED, ValueError),
    ],
)
def test_provider_reported_cost_rejects_invalid_values(
    amount,
    currency,
    source,
    exception,
) -> None:
    with pytest.raises(exception):
        ProviderReportedCost(amount, currency, source)


def test_provider_reported_cost_requires_currency() -> None:
    with pytest.raises(TypeError):
        ProviderReportedCost(Decimal("0.01"), source=UsageSource.UPSTREAM_REPORTED)


def test_litellm_provider_error_has_no_usage_metadata(monkeypatch) -> None:
    monkeypatch.setenv("FREELLMAPI_API_KEY", "test-only-key")
    upstream_error = litellm.exceptions.RateLimitError(
        "sensitive provider error",
        "openai",
        "openai/auto",
    )

    async def fake_acompletion(**kwargs):
        raise upstream_error

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    with pytest.raises(ProviderRateLimitError) as caught:
        asyncio.run(
            LiteLLMProvider().complete(
                _provider_config(),
                _model_config(),
                [{"role": "user", "content": "Hi"}],
            )
        )

    assert not hasattr(caught.value, "usage")


def test_litellm_provider_endpoint_and_credentials_are_isolated(monkeypatch) -> None:
    key_a = "SYNTHETIC_GATEWAY_A_KEY"
    key_b = "SYNTHETIC_GATEWAY_B_KEY"
    monkeypatch.setenv("GATEWAY_A_TEST_KEY", key_a)
    monkeypatch.setenv("GATEWAY_B_TEST_KEY", key_b)
    providers = ProviderAdapterRegistry(
        [
            ProviderConfig(
                id="gateway-a",
                adapter_type="litellm",
                base_url="https://gateway-a.invalid/v1",
                api_key_env="GATEWAY_A_TEST_KEY",
            ),
            ProviderConfig(
                id="gateway-b",
                adapter_type="litellm",
                base_url="https://gateway-b.invalid/v1",
                api_key_env="GATEWAY_B_TEST_KEY",
            ),
        ],
        {"litellm": LiteLLMProvider()},
    )
    models = [
        ModelConfig(
            id="gateway-a/model",
            name="Gateway A model",
            provider_id="gateway-a",
            provider_model_id="openai/model-a",
            context_length=4096,
        ),
        ModelConfig(
            id="gateway-b/model",
            name="Gateway B model",
            provider_id="gateway-b",
            provider_model_id="openai/model-b",
            context_length=4096,
        ),
    ]
    calls: list[dict[str, object]] = []

    async def fake_acompletion(**kwargs):
        calls.append(
            {
                "model": kwargs["model"],
                "api_base": kwargs["api_base"],
                "api_key": kwargs["api_key"],
            }
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    async def make_requests():
        for model in (models[0], models[1], models[0]):
            await providers.complete(model, [{"role": "user", "content": "Hi"}])

    asyncio.run(make_requests())

    assert calls == [
        {
            "model": "openai/model-a",
            "api_base": "https://gateway-a.invalid/v1",
            "api_key": key_a,
        },
        {
            "model": "openai/model-b",
            "api_base": "https://gateway-b.invalid/v1",
            "api_key": key_b,
        },
        {
            "model": "openai/model-a",
            "api_base": "https://gateway-a.invalid/v1",
            "api_key": key_a,
        },
    ]


@pytest.mark.parametrize(
    ("error_headers", "response_headers", "expected"),
    [
        ({"Retry-After": "12"}, None, "12"),
        ({"X-Provider-Trace": "trace"}, {"Retry-After": "30"}, "30"),
        ({"Retry-After": "12"}, {"Retry-After": "30"}, "12"),
        ({"Retry-After": "-1"}, {"Retry-After": "30"}, "30"),
        ({"Retry-After": "not-a-delay"}, None, None),
        (None, None, None),
    ],
)
def test_retry_after_uses_first_valid_header_source(
    error_headers,
    response_headers,
    expected,
) -> None:
    error = SimpleNamespace(
        headers=error_headers,
        response=(
            SimpleNamespace(headers=response_headers)
            if response_headers is not None
            else None
        ),
    )

    assert LiteLLMProvider._retry_after(error) == expected


@pytest.mark.parametrize(
    ("error_name", "expected_type", "expected_status", "retry_after"),
    [
        ("rate_limit", ProviderRateLimitError, 429, "12"),
        ("authentication", ProviderAuthenticationError, 401, None),
        ("permission", ProviderAuthenticationError, 403, None),
        ("bad_request", ProviderInvalidRequestError, 400, None),
        ("not_found", ProviderInvalidRequestError, 404, None),
        ("timeout", ProviderTimeoutError, 408, None),
        ("connection", ProviderConnectionError, 500, None),
        ("server", ProviderTransientError, 503, None),
    ],
)
def test_litellm_errors_are_normalized_without_provider_body(
    monkeypatch,
    error_name,
    expected_type,
    expected_status,
    retry_after,
) -> None:
    exceptions = litellm.exceptions
    error_factories = {
        "rate_limit": lambda: exceptions.RateLimitError(
            "sensitive provider body and test-only-key",
            "openai",
            "openai/auto",
            headers={"Retry-After": "12"},
        ),
        "authentication": lambda: exceptions.AuthenticationError(
            "sensitive provider body and test-only-key", "openai", "openai/auto"
        ),
        "permission": lambda: exceptions.PermissionDeniedError(
            "sensitive provider body and test-only-key",
            "openai",
            "openai/auto",
            response=httpx.Response(
                403,
                request=httpx.Request("POST", "http://provider.invalid/v1/chat/completions"),
            ),
        ),
        "bad_request": lambda: exceptions.BadRequestError(
            "sensitive provider body and test-only-key", "openai/auto", "openai"
        ),
        "not_found": lambda: exceptions.NotFoundError(
            "sensitive provider body and test-only-key", "openai/auto", "openai"
        ),
        "timeout": lambda: exceptions.Timeout(
            "sensitive provider body and test-only-key", "openai/auto", "openai"
        ),
        "connection": lambda: exceptions.APIConnectionError(
            "sensitive provider body and test-only-key", "openai", "openai/auto"
        ),
        "server": lambda: exceptions.ServiceUnavailableError(
            "sensitive provider body and test-only-key", "openai", "openai/auto"
        ),
    }
    upstream_error = error_factories[error_name]()

    async def failing_acompletion(**kwargs):
        raise upstream_error

    monkeypatch.setenv("FREELLMAPI_API_KEY", "test-only-key")
    monkeypatch.setattr(litellm, "acompletion", failing_acompletion)

    with pytest.raises(expected_type) as caught:
        asyncio.run(
            LiteLLMProvider().complete(
                _provider_config(),
                _model_config(),
                [{"role": "user", "content": "Hi"}],
            )
        )

    assert caught.value.status_code == expected_status
    assert caught.value.retry_after == retry_after
    assert "sensitive provider body" not in str(caught.value)
    assert "test-only-key" not in str(caught.value)
