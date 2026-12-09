from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from typing import Any, Protocol

from app.config import ModelConfig, ProviderConfig


class UsageSource(StrEnum):
    UPSTREAM_REPORTED = "upstream_reported"
    GATEWAY_REPORTED = "gateway_reported"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ProviderReportedCost:
    amount: Decimal
    currency: str
    source: UsageSource

    def __post_init__(self) -> None:
        if not isinstance(self.amount, Decimal):
            raise TypeError("Provider-reported cost must use Decimal.")
        if not self.amount.is_finite() or self.amount < 0:
            raise ValueError("Provider-reported cost must be finite and non-negative.")
        if not isinstance(self.source, UsageSource):
            raise TypeError("Provider-reported cost source must be a UsageSource.")
        if self.source is not UsageSource.UPSTREAM_REPORTED:
            raise ValueError("Provider-reported cost must have upstream provenance.")
        if (
            not isinstance(self.currency, str)
            or len(self.currency) != 3
            or not self.currency.isascii()
            or not self.currency.isalpha()
            or not self.currency.isupper()
        ):
            raise ValueError("Provider-reported cost must include a currency code.")


@dataclass(frozen=True)
class ProviderUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    usage_source: UsageSource = UsageSource.UNKNOWN
    provider_reported_cost: ProviderReportedCost | None = None

    def __post_init__(self) -> None:
        for field_name in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = getattr(self, field_name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{field_name} must be a non-negative integer.")
        if not isinstance(self.usage_source, UsageSource):
            raise TypeError("usage_source must identify a known provenance category.")
        if self.provider_reported_cost is not None and not isinstance(
            self.provider_reported_cost, ProviderReportedCost
        ):
            raise TypeError("provider_reported_cost must include trusted provenance.")


@dataclass(frozen=True)
class ProviderReply:
    content: str
    usage: ProviderUsage | None = None


class ProviderError(RuntimeError):
    category = "provider_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


class ProviderRateLimitError(ProviderError):
    category = "rate_limited"


class ProviderAuthenticationError(ProviderError):
    category = "authentication"


class ProviderConfigurationError(ProviderError):
    category = "configuration"


class ProviderInvalidRequestError(ProviderError):
    category = "invalid_request"


class ProviderTimeoutError(ProviderError):
    category = "timeout"


class ProviderConnectionError(ProviderError):
    category = "network"


class ProviderTransientError(ProviderError):
    category = "transient_server"


class ProviderAdapter(Protocol):
    async def complete(
        self,
        provider: ProviderConfig,
        model: ModelConfig,
        messages: list[dict[str, Any]],
    ) -> ProviderReply: ...

    async def check_health(self, provider: ProviderConfig, model: ModelConfig) -> None: ...


class Provider(Protocol):
    async def complete(self, model: ModelConfig, messages: list[dict[str, Any]]) -> ProviderReply: ...

    async def check_health(self, model: ModelConfig) -> None: ...
