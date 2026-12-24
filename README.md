# TylerByrnes

A global AI platform project.

A cross-platform, local-first AI platform designed for Windows, Linux and macOS. The project prioritises privacy, quality-preserving optimisation, and modular local AI capabilities. Cloud inference is intentionally out of scope for the initial release.

## Product principles

- Global audience; no country-specific product assumptions.
- Local-first execution and no required paid inference service.
- Quality-first optimisation: do not silently replace a selected model or lower its quality settings.
- Hardware-aware execution with transparent compatibility and performance estimates.
- Modular capabilities sharing a common orchestration and resource-management layer.
- Cross-platform support, verified through CI and real-device testing.
- User files remain local unless a user explicitly chooses a future remote feature.

## Current implementation

- FastAPI application factory and lifecycle management.
- Environment-based settings.
- Optional asynchronous PostgreSQL infrastructure and Alembic migration setup.
- Structured logging and health endpoints.
- Cross-platform hardware inventory endpoint (CPU, memory, storage, OS, detected GPUs).
- Advisory model resource assessment endpoint.
- Local Ollama chat API integration (requires Ollama installed and a model pulled locally).

The frontend, desktop shell, audio/video/image modules, advanced model routing and production packaging are not implemented yet.

## Requirements

- Python 3.13 (the current project manifest targets Python 3.13).
- `uv` for environment and dependency management.
- Ollama is optional for the backend and required only to use the local assistant endpoint.
- PostgreSQL is optional; the application runs with the database disabled by default.

## Setup (Windows PowerShell)

```powershell
# From the project root
uv sync --group test --group quality
Copy-Item .env.example .env
uv run uvicorn backend.app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the API documentation.

## Setup (Linux / macOS)

```bash
uv sync --group test --group quality
cp .env.example .env
uv run uvicorn backend.app.main:app --reload
```

## Local assistant setup

1. Install Ollama for your operating system from <https://ollama.com/>.
2. Start the Ollama service.
3. Pull a model that your machine can run, for example `ollama pull qwen2.5:3b`.
4. Start this API and call `POST /api/v1/assistant/chat` with the model name and message.

The example model is only a starting point; check its current availability, licence and hardware requirements before choosing a model for distribution.

## Useful endpoints

- `GET /` — service information
- `GET /health` — liveness-style health
- `GET /health/ready` — readiness, including PostgreSQL if enabled
- `GET /api/v1/system/hardware` — detected local hardware
- `POST /api/v1/system/resources/assess` — advisory resource assessment
- `POST /api/v1/assistant/chat` — local Ollama chat

## API examples

Read the current machine's hardware report:

```bash
curl http://127.0.0.1:8000/api/v1/system/hardware
```

Ask the local assistant (after Ollama is running and the model is installed):

```bash
curl -X POST http://127.0.0.1:8000/api/v1/assistant/chat \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5:3b","message":"Explain what this project does."}'
```

On Windows PowerShell, use `Invoke-RestMethod` or the API documentation at `/docs` if shell quoting differs.

## Tests and checks

```bash
uv run pytest
uv run ruff check .
uv run mypy backend
```

The resource assessment is advisory, not a guarantee. Actual model compatibility depends on the runtime, model architecture, context length, quantisation, drivers and concurrent workloads. The application must report constraints honestly and must not silently lower quality.

## Security

- Never commit `.env`, passwords, tokens, private keys or model credentials.
- Keep `.env.example` limited to placeholders and non-secret defaults.
- The local Ollama integration is restricted to a loopback address by configuration validation.
- Treat uploaded files and model files as untrusted input; add limits and validation before exposing upload endpoints.
