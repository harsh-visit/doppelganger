import os
from collections.abc import Mapping
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import Any

from app.config import ModelConfig, ProviderConfig
from app.providers.base import (
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderConnectionError,
    ProviderError,
    ProviderInvalidRequestError,
    ProviderRateLimitError,
    ProviderReply,
    ProviderTimeoutError,
    ProviderTransientError,
    ProviderUsage,
    UsageSource,
)


class LiteLLMProvider:
    async def complete(
        self,
        provider: ProviderConfig,
        model: ModelConfig,
        messages: list[dict[str, Any]],
    ) -> ProviderReply:
        result = await self._completion(provider, model, messages)
        content: Any = result.choices[0].message.content
        if isinstance(content, list):
            content = "\\n".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, Mapping)
                and part.get("type") == "text"
                and part.get("text")
            )
        if not isinstance(content, str) or not content:
            raise RuntimeError("Provider returned no text content.")
        return ProviderReply(
            content=content,
            usage=self._extract_usage(result),
        )

    @classmethod
    def _extract_usage(cls, result: Any) -> ProviderUsage | None:
        try:
            raw_usage = getattr(result, "usage", None)
        except Exception:  # noqa: BLE001
            return None
        if raw_usage is None:
            return None

        def get_value(field: str) -> Any:
            try:
                if isinstance(raw_usage, Mapping):
                    return raw_usage.get(field)
                return getattr(raw_usage, field, None)
            except Exception:  # noqa: BLE001
                return None

        prompt_tokens = cls._token_count(get_value("prompt_tokens"))
        completion_tokens = cls._token_count(get_value("completion_tokens"))
        total_tokens = cls._token_count(get_value("total_tokens"))
        if prompt_tokens is None and completion_tokens is None and total_tokens is None:
            return None

        return ProviderUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            usage_source=UsageSource.UNKNOWN,
        )

    @staticmethod
    def _token_count(value: Any) -> int | None:
        if type(value) is int and value >= 0:
            return value
        return None

    async def check_health(self, provider: ProviderConfig, model: ModelConfig) -> None:
        await self._completion(
            provider,
            model,
            [{"role": "user", "content": "ping"}],
            max_tokens=1,
        )

    async def _completion(
        self,
        provider: ProviderConfig,
        model: ModelConfig,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
    ) -> Any:
        import litellm

        params: dict[str, Any] = {
            "model": model.provider_model_id,
            "messages": messages,
            "api_key": self._api_key(provider),
            "api_base": provider.base_url,
        }
        if max_tokens is not None:
            params["max_tokens"] = max_tokens

        try:
            return await litellm.acompletion(**params)
        except (
            litellm.exceptions.RateLimitError,
            litellm.exceptions.AuthenticationError,
            litellm.exceptions.PermissionDeniedError,
            litellm.exceptions.BadRequestError,
            litellm.exceptions.NotFoundError,
            litellm.exceptions.Timeout,
            litellm.exceptions.APIConnectionError,
            litellm.exceptions.ServiceUnavailableError,
            litellm.exceptions.InternalServerError,
            litellm.exceptions.APIError,
        ) as error:
            raise self._normalize_error(error, litellm.exceptions) from error

    @staticmethod
    def _api_key(provider: ProviderConfig) -> str | None:
        if provider.api_key_env is None:
            return None
        api_key = os.getenv(provider.api_key_env)
        if not api_key:
            raise ProviderConfigurationError("Provider credentials are not configured.")
        return api_key

    @classmethod
    def _normalize_error(cls, error: Exception, exceptions: Any) -> ProviderError:
        status_code = cls._status_code(error)
        retry_after = cls._retry_after(error)

        if isinstance(error, exceptions.RateLimitError) or status_code == 429:
            return ProviderRateLimitError(
                "Provider rate limit reached.",
                status_code=status_code or 429,
                retry_after=retry_after,
            )
        if isinstance(
            error,
            (exceptions.AuthenticationError, exceptions.PermissionDeniedError),
        ) or status_code in (401, 403):
            return ProviderAuthenticationError(
                "Provider authentication or authorization failed.",
                status_code=status_code,
            )
        if isinstance(error, (exceptions.BadRequestError, exceptions.NotFoundError)) or (
            status_code in (400, 404, 422)
        ):
            return ProviderInvalidRequestError(
                "The provider rejected the model or request.",
                status_code=status_code,
            )
        if isinstance(error, exceptions.Timeout) or status_code == 408:
            return ProviderTimeoutError("The provider request timed out.", status_code=status_code)
        if isinstance(error, exceptions.APIConnectionError):
            return ProviderConnectionError("Could not connect to the provider.", status_code=status_code)
        if isinstance(
            error,
            (exceptions.ServiceUnavailableError, exceptions.InternalServerError),
        ) or (status_code is not None and 500 <= status_code < 600):
            return ProviderTransientError(
                "The provider is temporarily unavailable.",
                status_code=status_code,
            )
        return ProviderError("The provider request failed.", status_code=status_code)

    @staticmethod
    def _status_code(error: Exception) -> int | None:
        response = getattr(error, "response", None)
        for value in (
            getattr(error, "status_code", None),
            getattr(error, "provider_status_code", None),
            getattr(error, "exception_status_code", None),
            getattr(response, "status_code", None),
        ):
            if isinstance(value, int):
                return value
        return None

    @staticmethod
    def _retry_after(error: Exception) -> str | None:
        response = getattr(error, "response", None)
        for headers in (
            getattr(error, "headers", None),
            getattr(response, "headers", None),
        ):
            if headers is None:
                continue
            value = headers.get("Retry-After") or headers.get("retry-after")
            if not isinstance(value, str):
                continue
            value = value.strip()
            if not value or len(value) > 128 or any(ord(char) < 32 for char in value):
                continue
            try:
                if float(value) >= 0:
                    return value
            except ValueError:
                pass
            try:
                datetime.fromisoformat(value)
            except ValueError:
                try:
                    parsedate_to_datetime(value)
                except (TypeError, ValueError, OverflowError):
                    continue
            return value
        return None
