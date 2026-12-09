# Doppelgänger — Phase 1

A modular AI assistant foundation with a React/TypeScript frontend, FastAPI backend, LiteLLM provider adapter, and SQLite conversation storage. No model is assumed to exist or be available: configure model metadata and provider credentials explicitly.

## Requirements

- Python 3.11+
- Node.js 20+
- An API key for at least one configured model provider to send chat messages

## Backend setup

```sh
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp ../.env.example ../.env
```

Edit `.env` and configure providers and models separately:

```dotenv
DOPPELGANGER_PROVIDERS=[{"id":"gateway-a","adapter_type":"litellm","base_url":"http://localhost:3001/v1","api_key_env":"GATEWAY_A_API_KEY","enabled":true}]
DOPPELGANGER_MODELS=[{"id":"gateway-a/auto","name":"Gateway A Auto","provider_id":"gateway-a","provider_model_id":"openai/auto","capabilities":["chat"],"context_length":4096,"pricing":{},"quota":{}}]
GATEWAY_A_API_KEY=your-key
```

Replace the example IDs, endpoint, model identifier, context length, pricing, and quota with values appropriate to the provider. The model `id` is Doppelgänger's selection ID; `provider_model_id` is what the adapter sends upstream. Provider entries reference credential environment-variable names only—the key values stay in the backend environment and are never returned by the API. Multiple provider entries can use the same `adapter_type` with different endpoints and key-variable references.

The backend loads `.env` from the repository root. Authentication uses the `DOPPELGANGER_SESSION_*`, `DOPPELGANGER_CORS_ORIGINS`, and `DOPPELGANGER_AUTH_RATE_LIMIT_PER_MINUTE` settings shown in `.env.example`. The session cookie is `HttpOnly`, and its contents are random opaque tokens whose hashes are stored in SQLite. Keep `DOPPELGANGER_SESSION_COOKIE_SECURE=true` in deployed HTTPS environments. For local HTTP development only, set it to `false`; `SameSite=None` is rejected unless secure cookies are enabled. Add every trusted frontend origin to `DOPPELGANGER_CORS_ORIGINS`.

Registration is open to new users. Passwords must be at least 12 characters and are hashed with Argon2id. Login and registration are rate-limited. Authenticated unsafe requests require both an allowed `Origin` and a session-bound `X-CSRF-Token`; the frontend obtains this token from the session response and keeps it in memory. Configure a random `DOPPELGANGER_ADMIN_BOOTSTRAP_TOKEN` outside source control only when enrolling the first platform administrator. The token can be supplied during registration once; later bootstrap attempts cannot create another administrator. Remove the setting after initial enrollment.

`/health` is public. Chat, model/provider listing, conversations, settings, and usage require an authenticated session. Provider health-check actions additionally require a platform administrator. `POST /api/auth/logout`, `POST /api/auth/password`, and `POST /api/auth/account/delete` provide session revocation, password change, and account deletion. Account deletion requires the current password and removes the user's personal conversations; no provider credentials are exposed to clients.

The additive SQLite migration advances `PRAGMA user_version` to 3, preserving existing conversations and messages. Pre-authentication conversations have no owner and are deliberately inaccessible through authenticated conversation APIs; this release does not automatically claim or reassign legacy data. SQLite remains the current persistence implementation rather than a production-scale guarantee. For multi-instance or higher-write deployments, plan a separate migration to a server database such as PostgreSQL using explicit schema migrations and a database abstraction; do not copy the SQLite file while the service is running.

This is the initial authentication foundation, not a complete account-management product: email verification, password-reset delivery, OAuth/OIDC flows, organization invitations and membership management, and administrative user-management workflows are not implemented. An external identity table is reserved for future OAuth/SSO integration, but no OAuth flow is active. Each registration currently creates one personal tenant; there is no organization-sharing UI or invitation flow.

The prior model format using `provider`, `api_key_env`, and `requires_api_key` is normalized at settings load for compatibility. In particular, an existing `provider="openai"` model keeps its model ID as its provider-native ID and uses `OPENAI_API_BASE` if set. New configurations should use explicit provider entries instead.

The `pricing` and `quota` model fields are metadata only; they are not billing or quota enforcement. Provider status reports credential configuration separately from live health. A health check sends a minimal request and may incur a small charge.

The internal provider reply can carry optional validated token usage when LiteLLM returns it. Missing or invalid counts remain unavailable, and LiteLLM usage without explicit provenance is labeled `unknown`. Usage is not persisted or exposed through the chat API, and provider cost is neither extracted nor estimated.

Routing uses process-local provider/model health and cooldown state. By default, transient timeout, network, and server failures receive one retry per target, with exponential backoff and jitter; requests are capped at six total provider attempts and a 45-second deadline. Rate limits are not retried immediately: the router honors a valid `Retry-After` or uses a 30-second cooldown. All limits and backoff values can be adjusted with the `DOPPELGANGER_ROUTER_*` settings in `.env.example`.

The router enforces request deadlines by requesting cancellation of provider tasks. Python cannot forcibly terminate a coroutine that suppresses cancellation, so an already-started provider operation may continue after the client receives `504`; cancellation does not prove that the upstream request stopped. The router tracks at most 20 provider tasks, observes their eventual exceptions, and fails fast with `503` while that capacity is full. If tasks never finish, provider capacity remains unavailable until they finish or the process restarts. On application shutdown, the router cancels outstanding provider tasks and waits up to 0.5 seconds; cancellation-resistant tasks may still be running when shutdown continues. Lease cleanup and final runtime-state recording share a 0.1-second request cleanup allowance; pending lease cleanup remains tracked and token-validated.

Start the API from the repository root:

```sh
cd backend
uvicorn app.main:app --reload
```

The API is available at `http://localhost:8000`; interactive API documentation is at `/docs`. Without a configured model/provider, the API still starts and `/health` remains available, while chat returns a clear `503` configuration error.

## Frontend setup

```sh
cd frontend
npm install
npm run dev
```

Vite proxies `/api` requests to `http://localhost:8000`. Set `VITE_API_BASE_URL` only when using a different API origin. The frontend receives model metadata only, never provider credentials.

## Tests and build

```sh
cd backend
pytest
```

```sh
cd frontend
npm test
npm run build
```

## Current boundaries

- REST API and local SQLite persistence for user-owned conversations/messages, user settings/usage summaries, and allowlisted chat request/provider attempt telemetry.
- SQLite schema changes use additive `PRAGMA user_version` migrations. Telemetry writes and structured diagnostics use bounded background queues and remain fail-open; events or logs can be dropped if a queue is full or the process exits before queued work completes. On graceful shutdown, drained inactive request placeholders are marked incomplete; active requests are not reconciled, and a later terminal event can still complete an incomplete record. An abrupt process exit can leave placeholders pending.
- Provider/model registry populated only from `DOPPELGANGER_MODELS`.
- Pluggable provider and router interfaces; LiteLLM is the initial adapter.
- Fallback attempts are explicit in the returned model/provider metadata.
- Provider keys, external integrations, and assistant-triggered external actions are intentionally not exposed or implemented.
