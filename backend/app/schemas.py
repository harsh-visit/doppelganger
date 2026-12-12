from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, StringConstraints


class ModelResponse(BaseModel):
    id: str
    name: str
    provider: str
    capabilities: list[str]
    context_length: int
    pricing: dict[str, float]
    quota: dict[str, int | float | str]
    configured: bool


class ProviderStatus(BaseModel):
    provider: str
    configured: bool
    health: Literal["not_checked", "healthy", "unhealthy"]
    detail: str


class MessageResponse(BaseModel):
    id: int
    role: Literal["user", "assistant"]
    content: str
    model_id: str | None
    created_at: datetime


class ConversationResponse(BaseModel):
    id: UUID
    title: str
    created_at: datetime
    updated_at: datetime
    messages: list[MessageResponse] = Field(default_factory=list)


class CreateConversationRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=100_000)
    conversation_id: UUID | None = None
    model_id: str | None = None


class ChatResponse(BaseModel):
    conversation_id: UUID
    message: MessageResponse
    model_id: str
    provider: str
    fallback_used: bool
    route_reason: str | None = None


class RegisterRequest(BaseModel):
    full_name: str = Field(min_length=1, max_length=100)
    email: str = Field(min_length=3, max_length=254)
    phone_number: str | None = Field(default=None, max_length=30)
    password: str = Field(min_length=12, max_length=128)
    accepted_terms: bool = False
    bootstrap_admin_token: str | None = Field(default=None, max_length=512)


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class PasswordChangeRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=12, max_length=128)


class AuthenticatedUser(BaseModel):
    id: UUID
    email: str
    platform_role: Literal["user", "admin"]
    tenant_id: UUID
    tenant_role: Literal["owner", "admin", "member"]


class AuthSessionResponse(BaseModel):
    user: AuthenticatedUser
    csrf_token: str


class UserSettingsResponse(BaseModel):
    preferred_model_id: str | None = None


class UpdateUserSettingsRequest(BaseModel):
    preferred_model_id: str | None = Field(default=None, max_length=128)


class ModelUsageResponse(BaseModel):
    provider_id: str
    model_id: str
    attempts: int
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None


class UserUsageResponse(BaseModel):
    attempts: int
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    models: list[ModelUsageResponse]



class ProjectResponse(BaseModel):
    id: UUID
    tenant_id: UUID
    name: str
    project_key: str
    description: str
    status: Literal["active", "archived"]
    created_by_user_id: UUID | None
    created_at: datetime
    updated_at: datetime


class CreateProjectRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    project_key: str = Field(
        min_length=2, max_length=32, pattern=r"^[A-Za-z][A-Za-z0-9_-]*$"
    )
    description: str = Field(default="", max_length=2000)


class UpdateProjectRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    project_key: str | None = Field(
        default=None,
        min_length=2,
        max_length=32,
        pattern=r"^[A-Za-z][A-Za-z0-9_-]*$",
    )
    description: str | None = Field(default=None, max_length=2000)


class RequirementResponse(BaseModel):
    id: UUID
    project_id: UUID
    tenant_id: UUID
    requirement_number: int
    requirement_key: str
    title: str
    description: str
    priority: Literal["low", "medium", "high", "critical"]
    status: Literal["draft", "approved", "deprecated"]
    source: str
    created_by_user_id: UUID | None
    created_at: datetime
    updated_at: datetime


class CreateRequirementRequest(BaseModel):
    title: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=10000)
    priority: Literal["low", "medium", "high", "critical"] = "medium"
    source: str = Field(default="manual", min_length=1, max_length=1000)


class UpdateRequirementRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=10000)
    priority: Literal["low", "medium", "high", "critical"] | None = None
    status: Literal["draft", "approved", "deprecated"] | None = None
    source: str | None = Field(default=None, min_length=1, max_length=1000)


CriterionText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=3000),
]


class AcceptanceCriterionResponse(BaseModel):
    id: UUID
    requirement_id: UUID
    project_id: UUID
    tenant_id: UUID
    criterion_number: int
    criterion_key: str
    given: str
    when_action: str
    then_result: str
    scenario_type: Literal["positive", "negative", "boundary", "exception"]
    status: Literal["draft", "approved"]
    created_by_user_id: UUID | None
    created_at: datetime
    updated_at: datetime


class CreateAcceptanceCriterionRequest(BaseModel):
    given: CriterionText
    when_action: CriterionText
    then_result: CriterionText
    scenario_type: Literal["positive", "negative", "boundary", "exception"] = "positive"


class UpdateAcceptanceCriterionRequest(BaseModel):
    given: CriterionText | None = None
    when_action: CriterionText | None = None
    then_result: CriterionText | None = None
    scenario_type: Literal["positive", "negative", "boundary", "exception"] | None = None
    status: Literal["draft", "approved"] | None = None
