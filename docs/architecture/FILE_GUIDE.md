# Source file guide

## Backend entry and configuration

- `backend/app/main.py`: creates the FastAPI application, attaches routes and manages startup/shutdown.
- `backend/app/config/settings.py`: reads application settings from environment variables and `.env`.
- `backend/app/logging/setup.py`: configures structured application logs.

## Existing database foundation

- `backend/app/database/base.py`: shared SQLAlchemy model base.
- `backend/app/database/connection.py`: creates PostgreSQL URLs, engines and session factories.
- `backend/app/database/dependencies.py`: gives routes a database session when PostgreSQL is enabled.
- `backend/migrations/env.py`: Alembic migration integration.

PostgreSQL is optional in the local MVP. It is not needed to start the API or use the local assistant.

## New system inspection foundation

- `backend/app/system/hardware.py`: best-effort CPU, RAM, disk, OS and GPU inventory.
- `backend/app/system/schemas.py`: request/response contracts for resource assessment.
- `backend/app/system/resource_assessor.py`: compares caller-supplied requirements against available resources without changing model quality.
- `backend/app/system/api.py`: exposes hardware and resource assessment endpoints.

## New local assistant foundation

- `backend/app/assistant/schemas.py`: chat API request/response contracts.
- `backend/app/assistant/api.py`: validates requests and maps local runtime errors to HTTP responses.
- `backend/app/services/ollama.py`: calls the Ollama API on loopback; it does not call a cloud provider.

## Tests

- `backend/tests/test_health.py`: application and health lifecycle.
- `backend/tests/test_database.py`: database URL and session behaviour.
- `backend/tests/test_database_integration.py`: tests requiring a real PostgreSQL instance.
- `backend/tests/test_system_resources.py`: resource assessment policy.
- `backend/tests/test_assistant.py`: local assistant adapter/API boundary.
