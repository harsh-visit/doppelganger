import asyncio
import base64
import hmac
import logging
import sqlite3
import time
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError
from starlette.datastructures import UploadFile as StarletteUploadFile

from app.auth import (
    Principal,
    check_auth_rate_limit,
    clear_session_cookie,
    ensure_allowed_origin,
    finalize_login_attempt,
    get_current_principal,
    hash_password,
    issue_session,
    normalize_email,
    require_csrf,
    require_platform_admin,
    reserve_login_attempt,
    rotate_csrf_token,
    set_session_cookie,
    user_response,
    verify_login_password,
    verify_password,
)
from app.config import Settings, get_settings
from app.database import Database
from app.file_processing import process_uploads
from app.instrumentation import (
    ChatRequestContext,
    ChatRequestEvent,
    CompositeInstrumentationRecorder,
    InstrumentationRecorder,
    LoggingInstrumentationRecorder,
    RequestOutcome,
    active_request_ids,
    create_request_context,
    current_worker_instance_id,
    enqueue_instrumentation_log,
    log_diagnostic_safely,
    log_instrumentation_shutdown_failure_safely,
    log_request_context_initialization_failure_safely,
    log_request_event_failure_safely,
    record_request_safely,
    register_active_request,
    safe_error_category,
    safe_identifier,
    unregister_active_request,
)
from app.logging_config import configure_logging
from app.providers.base import ProviderError
from app.providers.litellm_provider import LiteLLMProvider
from app.providers.registry import ProviderAdapterRegistry
from app.registry import ModelRegistry
from app.router import (
    AllProvidersFailedError,
    ModelRouter,
    NoConfiguredProviderError,
    NoEligibleModelError,
    NoSuchModelError,
    ProviderCapacityExceededError,
    RequestDeadlineExceededError,
    RetryPolicy,
    RouterShuttingDownError,
)
from app.runtime_state import ProviderRuntimeStateService
from app.schemas import (
    AuthenticatedUser,
    AuthSessionResponse,
    ChatRequest,
    ChatResponse,
    ConversationResponse,
    CreateConversationRequest,
    LoginRequest,
    MessageResponse,
    ModelResponse,
    ModelUsageResponse,
    PasswordChangeRequest,
    ProviderStatus,
    ProjectResponse,
    CreateProjectRequest,
    UpdateProjectRequest,
    RequirementResponse,
    CreateRequirementRequest,
    UpdateRequirementRequest,
    AcceptanceCriterionResponse,
    CreateAcceptanceCriterionRequest,
    UpdateAcceptanceCriterionRequest,
    RegisterRequest,
    UpdateUserSettingsRequest,
    UserSettingsResponse,
    UserUsageResponse,
)
from app.sqlite_instrumentation import SQLiteInstrumentationRecorder

configure_logging()
logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    instrumentation_recorder: InstrumentationRecorder | None = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    provider = ProviderAdapterRegistry(
        app_settings.providers,
        {"litellm": LiteLLMProvider()},
    )
    registry = ModelRegistry(app_settings.models, provider)
    database = Database(app_settings.database_url)
    database.initialize()
    recorder = (
        instrumentation_recorder
        if instrumentation_recorder is not None
        else CompositeInstrumentationRecorder(
            LoggingInstrumentationRecorder(),
            SQLiteInstrumentationRecorder(database),
        )
    )
    runtime_state = ProviderRuntimeStateService()
    router = ModelRouter(
        registry,
        provider,
        runtime_state,
        instrumentation_recorder=recorder,
        context_output_reserve_tokens=app_settings.router_output_reserve_tokens,
        retry_policy=RetryPolicy(
            max_retries_per_target=app_settings.router_max_retries_per_target,
            max_total_attempts=app_settings.router_max_total_attempts,
            request_timeout_seconds=app_settings.router_request_timeout_seconds,
            backoff_base_seconds=app_settings.router_backoff_base_seconds,
            backoff_max_seconds=app_settings.router_backoff_max_seconds,
            backoff_jitter_seconds=app_settings.router_backoff_jitter_seconds,
            transient_cooldown_seconds=app_settings.router_transient_cooldown_seconds,
            rate_limit_cooldown_seconds=app_settings.router_rate_limit_cooldown_seconds,
        ),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            try:
                await router.shutdown()
            finally:
                writer_drained = True
                if isinstance(recorder, CompositeInstrumentationRecorder):
                    try:
                        closed = await asyncio.to_thread(recorder.close, 2.0)
                    except Exception as error:  # noqa: BLE001
                        log_instrumentation_shutdown_failure_safely(
                            type(error).__name__
                        )
                        writer_drained = False
                    else:
                        if not closed:
                            log_instrumentation_shutdown_failure_safely("Timeout")
                            writer_drained = False
                if writer_drained:
                    await _reconcile_incomplete_requests(
                        database,
                        current_worker_instance_id(),
                        active_request_ids(),
                    )

    application = FastAPI(
        title="Doppelgänger API",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.registry = registry
    application.state.database = database
    application.state.settings = app_settings
    application.state.provider = provider
    application.state.router = router
    application.state.runtime_state = runtime_state
    application.state.instrumentation_recorder = recorder
    application.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Content-Type", "X-CSRF-Token"],
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, error: Exception) -> JSONResponse:
        enqueue_instrumentation_log(
            logging.ERROR,
            "Unhandled request error",
            {
                "event_type": "unhandled_request_error",
                "error_type": type(error).__name__,
            },
            logger_name=logger.name,
        )
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    @application.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.post("/api/auth/register", response_model=AuthSessionResponse)
    def register(
        payload: RegisterRequest,
        request: Request,
        response: Response,
    ) -> AuthSessionResponse:
        ensure_allowed_origin(request)
        email = normalize_email(payload.email)
        full_name = payload.full_name.strip()
        phone_number = (payload.phone_number or "").strip() or None
        if not full_name:
            raise HTTPException(status_code=422, detail="Full name is required.")
        if not payload.accepted_terms:
            raise HTTPException(
                status_code=400,
                detail="You must accept the Terms of Service and Privacy Policy.",
            )
        check_auth_rate_limit(request, email, database, app_settings)
        requested_role = "user"
        configured_bootstrap = app_settings.admin_bootstrap_token
        if (
            configured_bootstrap is not None
            and payload.bootstrap_admin_token is not None
            and hmac.compare_digest(
                configured_bootstrap.get_secret_value(),
                payload.bootstrap_admin_token,
            )
        ):
            requested_role = "admin"

        user_id, tenant_id = uuid4(), uuid4()
        now = datetime.now(UTC).isoformat()
        try:
            assigned_role = database.create_user(
                user_id,
                tenant_id,
                email,
                hash_password(payload.password),
                now,
                platform_role=requested_role,
                full_name=full_name,
                phone_number=phone_number,
                terms_accepted_at=now,
                terms_version="1.0",
                privacy_version="1.0",
            )
        except sqlite3.IntegrityError as error:
            raise HTTPException(
                status_code=409,
                detail="An account with that email already exists.",
            ) from error
        account = {
            "id": str(user_id),
            "email": email,
            "platform_role": assigned_role,
            "tenant_id": str(tenant_id),
            "tenant_role": "owner",
        }
        principal, raw_token, csrf_token = issue_session(
            database,
            app_settings,
            account,
        )
        set_session_cookie(request, response, raw_token)
        return AuthSessionResponse(
            user=AuthenticatedUser(**user_response(principal)),
            csrf_token=csrf_token,
        )

    @application.post("/api/auth/login", response_model=AuthSessionResponse)
    def login(
        payload: LoginRequest,
        request: Request,
        response: Response,
    ) -> AuthSessionResponse:
        ensure_allowed_origin(request)
        email = normalize_email(payload.email)
        check_auth_rate_limit(request, email, database, app_settings)
        reservation, retry_after = reserve_login_attempt(email)
        if reservation is None:
            raise HTTPException(
                status_code=429,
                detail="Invalid email or password.",
                headers={"Retry-After": str(retry_after)},
            )
        try:
            user = database.get_user_by_email(email)
            authenticated = verify_login_password(user, payload.password)
        except BaseException:
            finalize_login_attempt(reservation, succeeded=None)
            raise
        if not authenticated:
            finalize_login_attempt(reservation, succeeded=False)
            raise HTTPException(status_code=401, detail="Invalid email or password.")
        finalize_login_attempt(reservation, succeeded=True)
        account = {
            "id": user["id"],
            "email": user["email"],
            "platform_role": user["platform_role"],
            "tenant_id": user["tenant_id"],
            "tenant_role": user["tenant_role"],
        }
        principal, raw_token, csrf_token = issue_session(
            database,
            app_settings,
            account,
        )
        set_session_cookie(request, response, raw_token)
        return AuthSessionResponse(
            user=AuthenticatedUser(**user_response(principal)),
            csrf_token=csrf_token,
        )

    @application.get("/api/auth/session", response_model=AuthSessionResponse)
    def current_session(
        response: Response,
        principal: Annotated[Principal, Depends(get_current_principal)],
    ) -> AuthSessionResponse:
        response.headers["Cache-Control"] = "no-store"
        csrf_token = rotate_csrf_token(database, principal)
        return AuthSessionResponse(
            user=AuthenticatedUser(**user_response(principal)),
            csrf_token=csrf_token,
        )

    @application.post("/api/auth/logout", status_code=204)
    def logout(
        request: Request,
        response: Response,
        principal: Annotated[Principal, Depends(require_csrf)],
    ) -> Response:
        database.revoke_session(
            principal.session_token_hash,
            datetime.now(UTC).isoformat(),
        )
        clear_session_cookie(request, response)
        response.status_code = 204
        return response

    @application.post("/api/auth/password", response_model=AuthSessionResponse)
    def change_password(
        payload: PasswordChangeRequest,
        request: Request,
        response: Response,
        principal: Annotated[Principal, Depends(require_csrf)],
    ) -> AuthSessionResponse:
        user = database.get_user_by_id(principal.user_id)
        if user is None or not verify_password(
            user["password_hash"],
            payload.current_password,
        ):
            raise HTTPException(status_code=400, detail="Current password is incorrect.")
        now = datetime.now(UTC).isoformat()
        database.update_user_password(
            principal.user_id,
            hash_password(payload.new_password),
            now,
        )
        database.revoke_user_sessions(principal.user_id, now)
        account = {
            "id": user["id"],
            "email": user["email"],
            "platform_role": user["platform_role"],
            "tenant_id": user["tenant_id"],
            "tenant_role": user["tenant_role"],
        }
        updated_principal, raw_token, csrf_token = issue_session(
            database,
            app_settings,
            account,
        )
        set_session_cookie(request, response, raw_token)
        return AuthSessionResponse(
            user=AuthenticatedUser(**user_response(updated_principal)),
            csrf_token=csrf_token,
        )

    @application.post("/api/auth/account/delete", status_code=204)
    def delete_account(
        payload: LoginRequest,
        request: Request,
        response: Response,
        principal: Annotated[Principal, Depends(require_csrf)],
    ) -> Response:
        user = database.get_user_by_id(principal.user_id)
        if (
            user is None
            or normalize_email(payload.email) != principal.email
            or not verify_password(user["password_hash"], payload.password)
        ):
            raise HTTPException(status_code=400, detail="Account confirmation failed.")
        database.delete_user(principal.user_id)
        clear_session_cookie(request, response)
        response.status_code = 204
        return response

    @application.get("/api/models", response_model=list[ModelResponse])
    async def list_models(
        principal: Annotated[Principal, Depends(get_current_principal)],
    ) -> list[ModelResponse]:
        return [
            ModelResponse(
                id=model.id,
                name=model.name,
                provider=model.provider_id,
                capabilities=model.capabilities,
                context_length=model.context_length,
                pricing=model.pricing,
                quota=model.quota,
                configured=registry.configured(model),
            )
            for model in registry.all()
        ]

    @application.get("/api/providers", response_model=list[ProviderStatus])
    async def provider_statuses(
        principal: Annotated[Principal, Depends(get_current_principal)],
    ) -> list[ProviderStatus]:
        return [
            ProviderStatus(
                provider=name,
                configured=configured,
                health="not_checked",
                detail=(
                    "Provider is enabled and configured; live provider health has not been checked."
                    if configured
                    else "Provider is disabled or required credentials are not configured."
                ),
            )
            for name, configured, _ in registry.provider_statuses()
        ]

    @application.get("/api/settings", response_model=UserSettingsResponse)
    async def get_user_settings(
        principal: Annotated[Principal, Depends(get_current_principal)],
    ) -> UserSettingsResponse:
        return UserSettingsResponse(
            preferred_model_id=database.get_user_preferred_model(
                principal.user_id,
                principal.tenant_id,
            )
        )

    @application.put("/api/settings", response_model=UserSettingsResponse)
    async def update_user_settings(
        payload: UpdateUserSettingsRequest,
        principal: Annotated[Principal, Depends(require_csrf)],
    ) -> UserSettingsResponse:
        if (
            payload.preferred_model_id is not None
            and registry.get(payload.preferred_model_id) is None
        ):
            raise HTTPException(status_code=404, detail="Model is not registered.")
        database.set_user_preferred_model(
            principal.user_id,
            principal.tenant_id,
            payload.preferred_model_id,
            datetime.now(UTC).isoformat(),
        )
        return UserSettingsResponse(preferred_model_id=payload.preferred_model_id)

    @application.get("/api/usage", response_model=UserUsageResponse)
    async def get_user_usage(
        principal: Annotated[Principal, Depends(get_current_principal)],
    ) -> UserUsageResponse:
        usage_rows = database.get_user_usage(principal.user_id, principal.tenant_id)
        models = [ModelUsageResponse(**dict(row)) for row in usage_rows]
        return UserUsageResponse(
            attempts=sum(model.attempts for model in models),
            prompt_tokens=_sum_nullable(model.prompt_tokens for model in models),
            completion_tokens=_sum_nullable(
                model.completion_tokens for model in models
            ),
            total_tokens=_sum_nullable(model.total_tokens for model in models),
            models=models,
        )

    @application.post("/api/providers/{provider_name}/health", response_model=ProviderStatus)
    async def check_provider_health(
        provider_name: str,
        principal: Annotated[Principal, Depends(require_platform_admin)],
    ) -> ProviderStatus:
        entry = next(
            (entry for entry in registry.provider_statuses() if entry[0] == provider_name),
            None,
        )
        if entry is None:
            raise HTTPException(status_code=404, detail="Provider is not registered.")
        _, configured, models = entry
        if not configured:
            return ProviderStatus(
                provider=provider_name,
                configured=False,
                health="not_checked",
                detail="Provider is disabled or required credentials are not configured.",
            )
        probe_model = next(
            (model for model in models if registry.configured(model)),
            None,
        )
        if probe_model is None:
            return ProviderStatus(
                provider=provider_name,
                configured=True,
                health="not_checked",
                detail="No configured model is available for a provider health check.",
            )
        try:
            await provider.check_health(probe_model)
        except ProviderError:
            enqueue_instrumentation_log(
                logging.WARNING,
                "Provider health check failed",
                {
                    "event_type": "provider_health_check_failure",
                    "provider": provider_name,
                },
                logger_name=logger.name,
            )
            return ProviderStatus(
                provider=provider_name,
                configured=True,
                health="unhealthy",
                detail="The provider health check failed; verify backend credentials and provider status.",
            )
        return ProviderStatus(
            provider=provider_name,
            configured=True,
            health="healthy",
            detail="The provider returned a successful health-check response.",
        )

    def require_project_admin(principal: Principal) -> None:
        if principal.tenant_role not in {"owner", "admin"}:
            raise HTTPException(
                status_code=403,
                detail="Organization owner or admin access is required.",
            )

    @application.get("/api/projects", response_model=list[ProjectResponse])
    async def list_projects(
        principal: Annotated[Principal, Depends(get_current_principal)],
        include_archived: bool = False,
    ) -> list[ProjectResponse]:
        rows = database.list_projects(
            principal.tenant_id,
            include_archived=include_archived,
        )
        return [ProjectResponse.model_validate(dict(row)) for row in rows]

    @application.post(
        "/api/projects",
        response_model=ProjectResponse,
        status_code=201,
    )
    async def create_project(
        payload: CreateProjectRequest,
        principal: Annotated[Principal, Depends(require_csrf)],
    ) -> ProjectResponse:
        require_project_admin(principal)
        now = datetime.now(UTC).isoformat()
        try:
            row = database.create_project(
                uuid4(),
                principal.tenant_id,
                payload.name,
                payload.project_key,
                payload.description,
                principal.user_id,
                now,
            )
        except sqlite3.IntegrityError as error:
            raise HTTPException(
                status_code=409,
                detail="A project with that key already exists in this organization.",
            ) from error
        return ProjectResponse.model_validate(dict(row))

    @application.get(
        "/api/projects/{project_id}",
        response_model=ProjectResponse,
    )
    async def get_project(
        project_id: UUID,
        principal: Annotated[Principal, Depends(get_current_principal)],
    ) -> ProjectResponse:
        row = database.get_project(project_id, principal.tenant_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Project not found.")
        return ProjectResponse.model_validate(dict(row))

    @application.patch(
        "/api/projects/{project_id}",
        response_model=ProjectResponse,
    )
    async def update_project(
        project_id: UUID,
        payload: UpdateProjectRequest,
        principal: Annotated[Principal, Depends(require_csrf)],
    ) -> ProjectResponse:
        require_project_admin(principal)
        existing = database.get_project(project_id, principal.tenant_id)
        if existing is None or existing["status"] != "active":
            raise HTTPException(status_code=404, detail="Project not found.")

        changes = payload.model_dump(exclude_unset=True)
        values = {
            "name": changes.get("name", existing["name"]),
            "project_key": changes.get("project_key", existing["project_key"]),
            "description": changes.get("description", existing["description"]),
        }
        if any(value is None for value in values.values()):
            raise HTTPException(status_code=422, detail="Project fields cannot be null.")

        try:
            row = database.update_project(
                project_id,
                principal.tenant_id,
                **values,
                now=datetime.now(UTC).isoformat(),
            )
        except sqlite3.IntegrityError as error:
            raise HTTPException(
                status_code=409,
                detail="A project with that key already exists in this organization.",
            ) from error

        if row is None:
            raise HTTPException(status_code=404, detail="Project not found.")
        return ProjectResponse.model_validate(dict(row))

    @application.delete("/api/projects/{project_id}", status_code=204)
    async def archive_project(
        project_id: UUID,
        principal: Annotated[Principal, Depends(require_csrf)],
    ) -> Response:
        require_project_admin(principal)
        archived = database.archive_project(
            project_id,
            principal.tenant_id,
            datetime.now(UTC).isoformat(),
        )
        if not archived:
            raise HTTPException(status_code=404, detail="Project not found.")
        return Response(status_code=204)

    @application.get(
        "/api/projects/{project_id}/requirements",
        response_model=list[RequirementResponse],
    )
    async def list_requirements(
        project_id: UUID,
        principal: Annotated[Principal, Depends(get_current_principal)],
    ) -> list[RequirementResponse]:
        project = database.get_project(project_id, principal.tenant_id)
        if project is None or project["status"] != "active":
            raise HTTPException(status_code=404, detail="Project not found.")
        return [
            RequirementResponse.model_validate(dict(row))
            for row in database.list_requirements(project_id, principal.tenant_id)
        ]

    @application.post(
        "/api/projects/{project_id}/requirements",
        response_model=RequirementResponse,
        status_code=201,
    )
    async def create_requirement(
        project_id: UUID,
        payload: CreateRequirementRequest,
        principal: Annotated[Principal, Depends(require_csrf)],
    ) -> RequirementResponse:
        try:
            row = database.create_requirement(
                uuid4(), project_id, principal.tenant_id, payload.title,
                payload.description, payload.priority, payload.source,
                principal.user_id, datetime.now(UTC).isoformat(),
            )
        except LookupError as error:
            raise HTTPException(status_code=404, detail="Active project not found.") from error
        return RequirementResponse.model_validate(dict(row))

    @application.get(
        "/api/projects/{project_id}/requirements/{requirement_id}",
        response_model=RequirementResponse,
    )
    async def get_requirement(
        project_id: UUID, requirement_id: UUID,
        principal: Annotated[Principal, Depends(get_current_principal)],
    ) -> RequirementResponse:
        row = database.get_requirement(requirement_id, project_id, principal.tenant_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Requirement not found.")
        return RequirementResponse.model_validate(dict(row))

    @application.patch(
        "/api/projects/{project_id}/requirements/{requirement_id}",
        response_model=RequirementResponse,
    )
    async def update_requirement(
        project_id: UUID, requirement_id: UUID, payload: UpdateRequirementRequest,
        principal: Annotated[Principal, Depends(require_csrf)],
    ) -> RequirementResponse:
        existing = database.get_requirement(requirement_id, project_id, principal.tenant_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="Requirement not found.")
        changes = payload.model_dump(exclude_unset=True)
        values = {
            "title": changes.get("title", existing["title"]),
            "description": changes.get("description", existing["description"]),
            "priority": changes.get("priority", existing["priority"]),
            "status": changes.get("status", existing["status"]),
            "source": changes.get("source", existing["source"]),
        }
        if any(value is None for value in values.values()):
            raise HTTPException(status_code=422, detail="Requirement fields cannot be null.")
        row = database.update_requirement(
            requirement_id, project_id, principal.tenant_id, **values,
            now=datetime.now(UTC).isoformat(),
        )
        if row is None:
            raise HTTPException(status_code=404, detail="Requirement not found.")
        return RequirementResponse.model_validate(dict(row))

    @application.get(
        "/api/projects/{project_id}/requirements/{requirement_id}/acceptance-criteria",
        response_model=list[AcceptanceCriterionResponse],
    )
    async def list_acceptance_criteria(
        project_id: UUID,
        requirement_id: UUID,
        principal: Annotated[Principal, Depends(get_current_principal)],
    ) -> list[AcceptanceCriterionResponse]:
        requirement = database.get_requirement(
            requirement_id, project_id, principal.tenant_id
        )
        if requirement is None:
            raise HTTPException(status_code=404, detail="Requirement not found.")
        rows = database.list_acceptance_criteria(
            requirement_id, project_id, principal.tenant_id
        )
        return [
            AcceptanceCriterionResponse.model_validate(dict(row))
            for row in rows
        ]

    @application.post(
        "/api/projects/{project_id}/requirements/{requirement_id}/acceptance-criteria",
        response_model=AcceptanceCriterionResponse,
        status_code=201,
    )
    async def create_acceptance_criterion(
        project_id: UUID,
        requirement_id: UUID,
        payload: CreateAcceptanceCriterionRequest,
        principal: Annotated[Principal, Depends(require_csrf)],
    ) -> AcceptanceCriterionResponse:
        try:
            row = database.create_acceptance_criterion(
                uuid4(), requirement_id, project_id, principal.tenant_id,
                payload.given, payload.when_action, payload.then_result,
                payload.scenario_type, principal.user_id,
                datetime.now(UTC).isoformat(),
            )
        except LookupError as error:
            raise HTTPException(
                status_code=404,
                detail="Active project and non-deprecated requirement not found.",
            ) from error
        return AcceptanceCriterionResponse.model_validate(dict(row))

    @application.get(
        "/api/projects/{project_id}/requirements/{requirement_id}/acceptance-criteria/{criterion_id}",
        response_model=AcceptanceCriterionResponse,
    )
    async def get_acceptance_criterion(
        project_id: UUID,
        requirement_id: UUID,
        criterion_id: UUID,
        principal: Annotated[Principal, Depends(get_current_principal)],
    ) -> AcceptanceCriterionResponse:
        row = database.get_acceptance_criterion(
            criterion_id, requirement_id, project_id, principal.tenant_id
        )
        if row is None:
            raise HTTPException(
                status_code=404, detail="Acceptance criterion not found."
            )
        return AcceptanceCriterionResponse.model_validate(dict(row))

    @application.patch(
        "/api/projects/{project_id}/requirements/{requirement_id}/acceptance-criteria/{criterion_id}",
        response_model=AcceptanceCriterionResponse,
    )
    async def update_acceptance_criterion(
        project_id: UUID,
        requirement_id: UUID,
        criterion_id: UUID,
        payload: UpdateAcceptanceCriterionRequest,
        principal: Annotated[Principal, Depends(require_csrf)],
    ) -> AcceptanceCriterionResponse:
        existing = database.get_acceptance_criterion(
            criterion_id, requirement_id, project_id, principal.tenant_id
        )
        if existing is None:
            raise HTTPException(
                status_code=404, detail="Acceptance criterion not found."
            )

        changes = payload.model_dump(exclude_unset=True)
        values = {
            "given": changes.get("given", existing["given"]),
            "when_action": changes.get("when_action", existing["when_action"]),
            "then_result": changes.get("then_result", existing["then_result"]),
            "scenario_type": changes.get(
                "scenario_type", existing["scenario_type"]
            ),
            "status": changes.get("status", existing["status"]),
        }
        if any(value is None for value in values.values()):
            raise HTTPException(
                status_code=422,
                detail="Acceptance criterion fields cannot be null.",
            )

        row = database.update_acceptance_criterion(
            criterion_id, requirement_id, project_id, principal.tenant_id,
            **values, now=datetime.now(UTC).isoformat(),
        )
        if row is None:
            raise HTTPException(
                status_code=404, detail="Acceptance criterion not found."
            )
        return AcceptanceCriterionResponse.model_validate(dict(row))

    @application.get("/api/conversations", response_model=list[ConversationResponse])
    async def list_conversations(
        principal: Annotated[Principal, Depends(get_current_principal)],
    ) -> list[ConversationResponse]:
        return database.list_conversations(principal.tenant_id, principal.user_id)

    @application.post(
        "/api/conversations",
        response_model=ConversationResponse,
        status_code=201,
    )
    async def create_conversation(
        payload: CreateConversationRequest,
        principal: Annotated[Principal, Depends(require_csrf)],
    ) -> ConversationResponse:
        now = datetime.now(UTC).isoformat()
        conversation_id = uuid4()
        database.create_conversation(
            conversation_id,
            payload.title or "New conversation",
            now,
            principal.tenant_id,
            principal.user_id,
        )
        conversation = database.get_conversation(
            conversation_id,
            principal.tenant_id,
            principal.user_id,
        )
        assert conversation is not None
        return conversation

    @application.delete("/api/conversations")
    async def clear_conversations(
        principal: Annotated[Principal, Depends(require_csrf)],
        exclude_conversation_id: UUID | None = None,
    ) -> dict[str, int]:
        deleted = database.delete_conversations(
            principal.tenant_id,
            principal.user_id,
            exclude_conversation_id,
        )
        return {"deleted": deleted}

    @application.get(
        "/api/conversations/{conversation_id}",
        response_model=ConversationResponse,
    )
    async def get_conversation(
        conversation_id: UUID,
        principal: Annotated[Principal, Depends(get_current_principal)],
    ) -> ConversationResponse:
        conversation = database.get_conversation(
            conversation_id,
            principal.tenant_id,
            principal.user_id,
        )
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return conversation

    @application.delete(
        "/api/conversations/{conversation_id}/messages/{message_id}"
    )
    async def delete_messages_from(
        conversation_id: UUID,
        message_id: int,
        principal: Annotated[Principal, Depends(require_csrf)],
    ) -> dict[str, int]:
        deleted = database.delete_messages_from(
            conversation_id,
            message_id,
            principal.tenant_id,
            principal.user_id,
        )
        if deleted is None:
            raise HTTPException(status_code=404, detail="User message not found.")
        return {"deleted": deleted}

    @application.post("/api/chat", response_model=ChatResponse)
    async def chat(
        request: Request,
        principal: Annotated[Principal, Depends(require_csrf)],
    ) -> ChatResponse:
        uploads: list[StarletteUploadFile] = []

        try:
            if isinstance(request, ChatRequest):
                payload = request
            else:
                content_type = request.headers.get("content-type", "")
                if content_type.startswith("multipart/form-data"):
                    form = await request.form()
                    raw_message = str(form.get("message") or "").strip()
                    file_items = form.getlist("files")
                    uploads = [
                        item for item in file_items
                        if isinstance(item, StarletteUploadFile)
                    ]

                    raw_payload = {
                        "message": (
                            raw_message
                            or (
                                "Please analyze the attached files."
                                if uploads else ""
                            )
                        ),
                        "conversation_id": form.get("conversation_id") or None,
                        "model_id": form.get("model_id") or None,
                    }
                else:
                    raw_payload = await request.json()

                payload = ChatRequest.model_validate(raw_payload)

        except ValidationError as error:
            raise HTTPException(
                status_code=422,
                detail=error.errors(),
            ) from error
        except (ValueError, TypeError) as error:
            raise HTTPException(
                status_code=422,
                detail="Invalid chat request body.",
            ) from error

        processed = await process_uploads(uploads)

        request_context: ChatRequestContext | None = None
        request_registered = False
        outcome = RequestOutcome.ROUTING_FAILED
        error_category: str | None = "internal_error"
        status_code: int | None = 500
        routed = None
        try:
            try:
                request_context = create_request_context(
                    payload.model_id,
                    user_id=principal.user_id,
                    tenant_id=principal.tenant_id,
                )
                register_active_request(request_context.request_id)
                request_registered = True
            except BaseException as error:
                log_request_context_initialization_failure_safely(error)
                raise

            try:
                effective_model_id = payload.model_id
                conversation_id = payload.conversation_id
                if conversation_id is None:
                    conversation_id = uuid4()
                    now = datetime.now(UTC).isoformat()
                    database.create_conversation(
                        conversation_id,
                        payload.message[:120],
                        now,
                        principal.tenant_id,
                        principal.user_id,
                    )
                elif database.get_conversation(
                    conversation_id,
                    principal.tenant_id,
                    principal.user_id,
                ) is None:
                    raise HTTPException(status_code=404, detail="Conversation not found.")

                conversation = database.get_conversation(
                    conversation_id,
                    principal.tenant_id,
                    principal.user_id,
                )
                assert conversation is not None
                extracted_content = processed.extracted_text.strip()
                persisted_content = payload.message
                if extracted_content:
                    persisted_content += "\\n\\n" + extracted_content
                if processed.images:
                    image_names = ", ".join(
                        image.filename for image in processed.images
                    )
                    persisted_content += f"\\n\\n[Attached images: {image_names}]"

                now = datetime.now(UTC).isoformat()
                database.add_message(
                    conversation_id,
                    "user",
                    persisted_content,
                    None,
                    now,
                    principal.tenant_id,
                    principal.user_id,
                )
                database.update_title_if_default(
                    conversation_id,
                    payload.message,
                    principal.tenant_id,
                    principal.user_id,
                )
                messages = [
                    {"role": message.role, "content": message.content}
                    for message in conversation.messages
                ]

                if processed.images:
                    user_content = [
                        {"type": "text", "text": persisted_content}
                    ]
                    for image in processed.images:
                        encoded_image = base64.b64encode(image.data).decode("ascii")
                        user_content.append({
                            "type": "image_url",
                            "image_url": {
                                "url": (
                                    f"data:{image.mime_type};base64,{encoded_image}"
                                )
                            },
                        })
                    messages.append({"role": "user", "content": user_content})
                else:
                    messages.append({
                        "role": "user",
                        "content": persisted_content,
                    })
            except HTTPException:
                raise
            except Exception:
                outcome = RequestOutcome.PERSISTENCE_FAILED
                error_category = "persistence_error"
                status_code = 500
                raise

            try:
                if processed.images:
                    routed = await router.complete(
                        messages,
                        effective_model_id,
                        request_context=request_context,
                        requires_vision=True,
                    )
                else:
                    routed = await router.complete(
                        messages,
                        effective_model_id,
                        request_context=request_context,
                    )
            except NoConfiguredProviderError as error:
                outcome = RequestOutcome.ROUTING_FAILED
                error_category = "configuration"
                status_code = 503
                raise HTTPException(status_code=503, detail=str(error)) from error
            except NoSuchModelError as error:
                outcome = RequestOutcome.ROUTING_FAILED
                error_category = "model_not_found"
                status_code = 404
                raise HTTPException(status_code=404, detail=str(error)) from error
            except NoEligibleModelError as error:
                outcome = RequestOutcome.ROUTING_FAILED
                error_category = "no_eligible_model"
                status_code = 503
                raise HTTPException(status_code=503, detail=str(error)) from error
            except AllProvidersFailedError as error:
                cause = error.__cause__
                outcome = RequestOutcome.PROVIDER_FAILED
                error_category = safe_error_category(
                    cause.category if isinstance(cause, ProviderError) else None
                )
                status_code = 502
                raise HTTPException(status_code=502, detail=str(error)) from error
            except RequestDeadlineExceededError as error:
                outcome = RequestOutcome.DEADLINE_EXCEEDED
                error_category = "timeout"
                status_code = 504
                raise HTTPException(
                    status_code=504,
                    detail="The chat request exceeded its deadline.",
                ) from error
            except ProviderCapacityExceededError as error:
                outcome = RequestOutcome.CAPACITY_REJECTED
                error_category = "capacity"
                status_code = 503
                raise HTTPException(status_code=503, detail=str(error)) from error
            except RouterShuttingDownError as error:
                outcome = RequestOutcome.ROUTING_FAILED
                error_category = "router_shutdown"
                status_code = 503
                raise HTTPException(status_code=503, detail=str(error)) from error
            except asyncio.CancelledError:
                raise
            except Exception:
                outcome = RequestOutcome.PROVIDER_FAILED
                error_category = "provider_error"
                status_code = 500
                raise

            try:
                assistant_created_at = datetime.now(UTC).isoformat()
                assistant_id = database.add_message(
                    conversation_id,
                    "assistant",
                    routed.reply.content,
                    routed.model.id,
                    assistant_created_at,
                    principal.tenant_id,
                    principal.user_id,
                )
            except Exception:
                outcome = RequestOutcome.PERSISTENCE_FAILED
                error_category = "persistence_error"
                status_code = 500
                raise

            response = ChatResponse(
                conversation_id=conversation_id,
                message=MessageResponse(
                    id=assistant_id,
                    role="assistant",
                    content=routed.reply.content,
                    model_id=routed.model.id,
                    created_at=assistant_created_at,
                ),
                model_id=routed.model.id,
                provider=routed.model.provider_id,
                fallback_used=routed.fallback_used,
                route_reason=routed.route_reason,
            )
            outcome = RequestOutcome.SUCCEEDED
            error_category = None
            status_code = 200
            return response
        except asyncio.CancelledError:
            outcome = RequestOutcome.CANCELLED
            error_category = None
            status_code = None
            raise
        except HTTPException as error:
            if status_code == 500 and error_category == "internal_error":
                status_code = error.status_code
                error_category = (
                    "not_found" if error.status_code == 404 else "provider_error"
                )
            raise
        except Exception:
            if status_code == 500 and error_category == "internal_error":
                outcome = RequestOutcome.ROUTING_FAILED
            raise
        finally:
            try:
                if request_context is not None:
                    try:
                        ended_at = datetime.now(UTC)
                        requested_model = (
                            registry.get(request_context.requested_model_id)
                            if request_context.requested_model_id is not None
                            else None
                        )
                        record_request_safely(
                            recorder,
                            ChatRequestEvent(
                                request_id=request_context.request_id,
                                worker_instance_id=request_context.worker_instance_id,
                                outcome=outcome,
                                started_at=request_context.started_at,
                                ended_at=ended_at,
                                duration_ms=max(
                                    0.0,
                                    (
                                        time.monotonic()
                                        - request_context.started_monotonic
                                    )
                                    * 1000,
                                ),
                                requested_model_id=request_context.requested_model_id,
                                requested_provider_id=(
                                    safe_identifier(requested_model.provider_id)
                                    if requested_model is not None
                                    else None
                                ),
                                final_model_id=(
                                    safe_identifier(routed.model.id)
                                    if routed is not None
                                    else None
                                ),
                                final_provider_id=(
                                    safe_identifier(routed.model.provider_id)
                                    if routed is not None
                                    else None
                                ),
                                fallback_used=(
                                    routed.fallback_used if routed is not None else False
                                ),
                                error_category=(
                                    safe_error_category(error_category)
                                    if error_category is not None
                                    else None
                                ),
                                status_code=status_code,
                                user_id=request_context.user_id,
                                tenant_id=request_context.tenant_id,
                            ),
                        )
                    except BaseException as error:  # noqa: BLE001
                        log_request_event_failure_safely(error)
            finally:
                if request_registered and request_context is not None:
                    unregister_active_request(request_context.request_id)

    return application


def _sum_nullable(values: Iterable[int | None]) -> int | None:
    present = [value for value in values if value is not None]
    return sum(present) if present else None


async def _reconcile_incomplete_requests(
    database: Database,
    worker_instance_id: str,
    active_ids: frozenset[UUID],
) -> None:
    try:
        await asyncio.wait_for(
            asyncio.to_thread(
                database.reconcile_incomplete_requests,
                worker_instance_id,
                active_ids,
            ),
            timeout=1.0,
        )
    except Exception as error:  # noqa: BLE001
        log_diagnostic_safely(
            "Incomplete request reconciliation failed",
            event_type="request_reconciliation_failure",
            error_type=type(error).__name__,
        )


app = create_app()
