import os
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(ENV_FILE)


class ProviderConfig(BaseModel):
    id: str = Field(min_length=1)
    adapter_type: str = Field(min_length=1)
    base_url: str | None = None
    api_key_env: str | None = None
    enabled: bool = True


class ModelConfig(BaseModel):
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    provider_id: str = Field(min_length=1)
    provider_model_id: str = Field(min_length=1)
    capabilities: list[str] = Field(default_factory=lambda: ["chat"])
    specializations: list[str] = Field(default_factory=list)
    context_length: int = Field(gt=0)
    pricing: dict[str, float] = Field(default_factory=dict)
    quota: dict[str, int | float | str] = Field(default_factory=dict)

    @property
    def quota_exhausted(self) -> bool:
        quota = self.quota

        exhausted = quota.get("exhausted")
        if exhausted is True or str(exhausted).strip().lower() in {"true", "yes", "1"}:
            return True

        status = str(quota.get("status", "")).strip().lower()
        if status in {"exhausted", "depleted", "blocked"}:
            return True

        for key in ("remaining_requests", "remaining_tokens"):
            value = quota.get(key)
            if value is not None:
                try:
                    if float(value) <= 0:
                        return True
                except (TypeError, ValueError):
                    pass

        return False

    @model_validator(mode="before")
    @classmethod
    def default_provider_model_id(cls, value: Any) -> Any:
        if isinstance(value, Mapping) and not value.get("provider_model_id"):
            normalized = dict(value)
            normalized["provider_model_id"] = normalized.get("id")
            return normalized
        return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOPPELGANGER_",
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    providers: list[ProviderConfig] = Field(default_factory=list)
    models: list[ModelConfig] = Field(default_factory=list)
    database_url: str = "sqlite:///./data/doppelganger.db"
    cors_origins: Annotated[list[str], Field(default_factory=lambda: ["http://localhost:5173"])]
    session_cookie_name: str = "doppelganger_session"
    session_cookie_secure: bool = True
    session_cookie_samesite: Literal["lax", "strict", "none"] = "lax"
    session_ttl_hours: int = Field(default=336, ge=1, le=2160)
    auth_rate_limit_per_minute: int = Field(default=10, ge=1, le=100)
    admin_bootstrap_token: SecretStr | None = None
    router_max_retries_per_target: int = Field(default=1, ge=0, le=3)
    router_max_total_attempts: int = Field(default=6, ge=1, le=20)
    router_request_timeout_seconds: float = Field(default=45.0, gt=0, le=300)
    router_backoff_base_seconds: float = Field(default=0.25, ge=0, le=10)
    router_backoff_max_seconds: float = Field(default=2.0, gt=0, le=30)
    router_backoff_jitter_seconds: float = Field(default=0.1, ge=0, le=10)
    router_transient_cooldown_seconds: float = Field(default=1.0, ge=0, le=3600)
    router_rate_limit_cooldown_seconds: float = Field(default=30.0, gt=0, le=3600)
    router_output_reserve_tokens: int = Field(default=1024, ge=0, le=32768)

    @model_validator(mode="after")
    def validate_auth_cookie_settings(self) -> "Settings":
        if self.session_cookie_samesite == "none" and not self.session_cookie_secure:
            raise ValueError("SameSite=None requires secure session cookies.")
        return self

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_model_settings(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value

        data = dict(value)
        raw_providers = data.get("providers") or []
        raw_models = data.get("models") or []
        if not isinstance(raw_providers, (list, tuple)) or not isinstance(
            raw_models, (list, tuple)
        ):
            return value
        provider_entries = [
            item.model_dump() if isinstance(item, BaseModel) else dict(item)
            for item in raw_providers
            if isinstance(item, (BaseModel, Mapping))
        ]
        model_entries = [
            item.model_dump() if isinstance(item, BaseModel) else dict(item)
            for item in raw_models
            if isinstance(item, (BaseModel, Mapping))
        ]
        if len(provider_entries) != len(raw_providers) or len(model_entries) != len(raw_models):
            return value
        explicit_provider_ids = {provider.get("id") for provider in provider_entries}
        generated_providers: dict[str, dict[str, Any]] = {}
        normalized_models: list[dict[str, Any]] = []

        for model in model_entries:
            legacy_provider = model.pop("provider", None)
            legacy_key_env = model.pop("api_key_env", None)
            requires_api_key = model.pop("requires_api_key", True)
            if model.get("provider_id") is None and legacy_provider:
                model["provider_id"] = legacy_provider
                model.setdefault("provider_model_id", model.get("id"))
                if legacy_provider not in explicit_provider_ids:
                    api_key_env = (
                        (legacy_key_env or f"{legacy_provider.upper()}_API_KEY")
                        if requires_api_key
                        else None
                    )
                    provider_config = {
                        "id": legacy_provider,
                        "adapter_type": "litellm",
                        "base_url": (
                            os.getenv("OPENAI_API_BASE")
                            if legacy_provider.lower() == "openai"
                            else None
                        ),
                        "api_key_env": api_key_env,
                        "enabled": True,
                    }
                    previous = generated_providers.get(legacy_provider)
                    if previous is not None and previous != provider_config:
                        raise ValueError(
                            "Legacy models with different endpoint or credential settings "
                            "must use separate provider configurations."
                        )
                    if previous is None:
                        generated_providers[legacy_provider] = provider_config
                        provider_entries.append(provider_config)
            model.setdefault("provider_model_id", model.get("id"))
            normalized_models.append(model)

        data["providers"] = provider_entries
        data["models"] = normalized_models
        return data


@lru_cache
def get_settings() -> Settings:
    return Settings()
