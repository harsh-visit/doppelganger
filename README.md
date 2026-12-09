# Doppelgänger

**Quality Engineering Intelligence Platform — QA-first product direction**

Doppelgänger is evolving into a business-oriented platform for software quality engineering. Its long-term goal is to help engineering teams connect requirements, test cases, defects, code changes, and release evidence so they can understand change impact, investigate failures, and make better-supported software delivery decisions.

The current repository is the technical foundation: a React/TypeScript application, FastAPI backend, configurable AI model routing, authentication, conversation persistence, and document/image processing. The QA intelligence capabilities described in the product strategy are planned work, not features that should be assumed to exist today.

> **Product principle:** AI-generated analysis must be reviewable, traceable to evidence, and explicit about uncertainty. Consequential QA and release decisions remain under human control.

## Product direction

The initial product focus is **Requirements-to-Regression Intelligence**:

1. Ingest a requirement, user story, defect report, or change summary.
2. Extract requirements, acceptance criteria, assumptions, and ambiguities.
3. Generate structured positive, negative, boundary, and exception test scenarios.
4. Link proposed test cases to their source requirements.
5. Help QA teams review, edit, approve, and organize test cases.
6. Use available project context to suggest related tests and potential regression areas.
7. Explain recommendations with evidence and limitations.

The broader platform vision includes a Quality Context Graph, evidence-backed analysis, change-impact intelligence, failure investigation, and release assurance.

See [docs/PRODUCT_STRATEGY.md](docs/PRODUCT_STRATEGY.md) for the product thesis, target customers, differentiation, MVP scope, business model, architecture direction, and roadmap.

## Current implementation

The existing codebase currently provides:

- React, TypeScript, and Vite frontend.
- Python and FastAPI backend.
- Configurable provider/model registry and LiteLLM-based provider adapter.
- Task classification, model ranking, retry, fallback, and provider cooldown handling.
- User registration, login, session management, and CSRF protection.
- User-owned conversations and messages stored in SQLite.
- PDF, DOCX, TXT, Markdown, CSV, and common image attachment processing.
- Image OCR support through Pillow and Tesseract when configured.
- Backend and frontend automated test suites.

These are foundation capabilities. They do not yet constitute the planned QA intelligence platform.

## Repository structure

```text
.
├── backend/
│   ├── app/          # FastAPI application, routing, providers, persistence
│   └── tests/        # Backend tests
├── frontend/
│   └── src/          # React application and UI
├── docs/
│   └── PRODUCT_STRATEGY.md
├── .env.example
└── README.md
```

## Requirements

- Python 3.11+
- Node.js 20+
- At least one configured AI provider/model to use chat functionality
- Tesseract OCR installed if local OCR is required

## Local development

### 1. Clone the repository

```sh
git clone https://github.com/harsh-visit/doppelganger.git
cd doppelganger
```

### 2. Configure the backend

```sh
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cd ..
cp .env.example .env
```

Edit the root `.env` file to configure provider and model metadata. Example:

```dotenv
DOPPELGANGER_PROVIDERS=[{"id":"gateway-a","adapter_type":"litellm","base_url":"http://localhost:3001/v1","api_key_env":"GATEWAY_A_API_KEY","enabled":true}]
DOPPELGANGER_MODELS=[{"id":"gateway-a/auto","name":"Gateway A Auto","provider_id":"gateway-a","provider_model_id":"openai/auto","capabilities":["chat"],"context_length":4096,"pricing":{},"quota":{}}]
GATEWAY_A_API_KEY=your-key
```

Replace the example endpoint, IDs, model identifier, context length, and credential with values supplied by your provider. Keep real credentials in `.env`; never commit them.

The backend loads `.env` from the repository root. Authentication settings, CORS origins, session-cookie options, rate limits, and the optional first-admin bootstrap token are documented in `.env.example`.

For local HTTP development, configure the session cookie for non-secure local use. For deployed HTTPS environments, keep secure cookies enabled and set trusted frontend origins explicitly. Remove the admin bootstrap token after initial administrator enrollment.

### 3. Start the backend

From the repository root:

```sh
cd backend
uvicorn app.main:app --reload
```

The API is available at `http://localhost:8000`; interactive API documentation is available at `http://localhost:8000/docs`.

Without a configured provider/model, the API can start and its health endpoint remains available, but chat requests cannot be completed.

### 4. Start the frontend

In a second terminal:

```sh
cd frontend
npm install
npm run dev
```

Vite proxies `/api` requests to `http://localhost:8000`. Set `VITE_API_BASE_URL` only when using a different API origin.

## Tests

Backend:

```sh
cd backend
source .venv/bin/activate
pytest
```

Frontend:

```sh
cd frontend
npm test
npm run build
```

Run relevant tests and builds before committing changes.

## Architecture and current boundaries

- The backend currently uses SQLite. This is the existing development persistence implementation, not a claim of production-scale multi-tenant readiness.
- The database layer currently supports SQLite URLs only. A PostgreSQL migration is required before production multi-tenant or higher-concurrency business use.
- Existing authentication creates a personal tenant for each registration. Organization sharing, invitations, and organization-level membership management are not yet implemented.
- Provider/model availability is configured through environment metadata; no specific model or provider is assumed to exist.
- Provider credentials remain in the backend environment and are not returned to the frontend.
- Model pricing and quota fields are metadata, not billing or quota enforcement.
- Provider health and retry state have process-local limitations.
- External business-system integrations and assistant-triggered external actions are not implemented.
- The QA domain model, quality context graph, evidence engine, test generation workflows, regression analysis, and release assurance are planned capabilities.

See [docs/PRODUCT_STRATEGY.md](docs/PRODUCT_STRATEGY.md) for planned architecture and delivery boundaries.

## Development principles

- Build one valuable business workflow at a time.
- Inspect existing code before changing architecture.
- Keep domain logic separate from generic AI orchestration.
- Preserve evidence and source provenance for generated conclusions.
- Validate model output before persisting or acting on it.
- Never fabricate integrations, test executions, evidence, or completed actions.
- Keep human approval for consequential QA and release decisions.
- Add automated tests with each meaningful capability.
- Commit and push each validated milestone immediately.

## Project status

Doppelgänger is at the beginning of its transition from a general-purpose AI workspace foundation to a QA-first Quality Engineering Intelligence Platform. The strategy is documented; the product transformation is underway and should be tracked through small, tested, clearly committed milestones.
