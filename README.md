# TylerByrnes

**An open-source, local-first AI platform for discovering, managing, and running AI models.**

TylerByrnes is an extensible AI platform designed to bring different AI models and capabilities together through a unified application.

The project aims to make AI models easier to discover, download, manage, and run across different AI runtimes, while prioritising privacy, hardware awareness, and quality-preserving optimisation.

The initial development focuses on the Python backend, model management, runtime integration, and local AI inference.

## Vision

Our vision is to build a global AI platform that makes modern AI capabilities accessible through a unified experience.

The long-term goal is to support:

- Local and cloud AI inference.
- Multiple AI models and providers.
- Text generation, reasoning, and coding.
- Audio transcription and speech generation.
- Video understanding and processing.
- Image generation and understanding.
- Hardware-aware model recommendations.
- Model discovery, installation, and management.
- A unified interface for different AI capabilities.

These are long-term goals. Not every capability is implemented yet.

## Core Principles

- **Local-first:** Prioritise running AI models locally whenever practical.
- **Privacy:** Keep user data and local files under the user's control.
- **Quality-first:** Avoid unnecessary reductions in model quality when optimising resource usage.
- **Hardware-aware:** Consider available CPU, GPU, VRAM, and system memory when assessing model requirements.
- **Modular architecture:** Keep models, runtimes, APIs, and application services independently extensible.
- **Cross-platform direction:** Aim for Windows, Linux, and macOS support.
- **Open source:** Build an extensible platform with transparent development.

## Current Implementation

The project currently includes the following backend capabilities.

### Application Foundation

- FastAPI application.
- Centralised application settings.
- Structured logging.
- Health and readiness endpoints.
- Optional PostgreSQL integration.
- Database migration foundation using Alembic.

### Model Management

- Model catalogue and discovery.
- Hugging Face model discovery.
- Model metadata normalisation.
- Installed model inventory.
- Model inspection.
- Model download and installation.
- Model deletion.
- Download progress streaming.

### Runtime Management

- Runtime registry and runtime abstraction.
- Runtime health checks.
- Runtime model inventory.
- Runtime model inspection.
- Runtime model downloads.
- Runtime model deletion.
- Ollama integration.
- Local Ollama process management.

### Hardware and System Capabilities

- Hardware inventory.
- CPU and memory information.
- GPU information where available.
- Advisory model resource assessment.

### AI Assistant

- Local assistant chat API.
- Ollama-backed inference.
- Runtime-based model access.

## Development Status

| Component | Status |
|---|---|
| FastAPI backend | Implemented |
| Application configuration | Implemented |
| Health endpoints | Implemented |
| Model catalogue | Implemented |
| Hugging Face discovery | Implemented |
| Installed model management | Implemented |
| Runtime abstraction | Implemented |
| Ollama integration | Implemented |
| Hardware inventory | Implemented |
| Resource assessment | Implemented |
| Local assistant API | Implemented |
| Frontend interface | Planned |
| Desktop application | Planned |
| Cloud inference providers | Planned |
| Advanced AI orchestration | Planned |
| Audio and speech capabilities | Planned |
| Video AI capabilities | Planned |
| Image generation | Planned |

Implementation status will change as development progresses.

## Architecture

The project is being developed with a modular architecture.

```text
TylerByrnes/
|
+-- backend/
|   +-- app/
|   |   +-- api/
|   |   +-- assistant/
|   |   +-- core/
|   |   +-- database/
|   |   +-- models/
|   |   +-- runtimes/
|   |   +-- system/
|   |   +-- main.py
|   |
|   +-- tests/
|
+-- docs/
|   +-- architecture/
|
+-- .env.example
+-- .gitignore
+-- LICENSE
+-- pyproject.toml
+-- README.md
```

Local runtime data, including downloaded Ollama models, is stored separately from the source code and must not be committed to version control.

The architecture separates the main responsibilities:

- **API layer:** Exposes application functionality through HTTP endpoints.
- **Model layer:** Handles model discovery, metadata, and installed model management.
- **Runtime layer:** Provides a common interface for different AI runtimes.
- **Assistant layer:** Handles AI assistant interactions.
- **System layer:** Collects hardware information and assesses resource requirements.
- **Database layer:** Provides the foundation for persistent application data.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| FastAPI | Backend API framework |
| Pydantic | Data validation and settings |
| uv | Python package and project management |
| Ollama | Local AI model runtime |
| Hugging Face Hub | Model discovery |
| PostgreSQL | Optional database |
| Alembic | Database migrations |
| Pytest | Automated testing |
| Ruff | Code quality and linting |

## Requirements

- Python 3.13
- uv
- Git
- Windows, Linux, or macOS
- Ollama (optional, for local model inference)
- PostgreSQL (optional)

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/tylerbyrnes7/TylerByrnes.git
cd TylerByrnes
```

### 2. Install dependencies

```bash
uv sync --group test --group quality --group dev
```

### 3. Configure environment variables

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

On Linux or macOS:

```bash
cp .env.example .env
```

Review `.env` and adjust settings if necessary.

### 4. Start the backend

```bash
uv run uvicorn backend.app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## Local AI Inference

TylerByrnes currently integrates with Ollama for local model inference.

Install Ollama separately if you want to use local AI models.

For example, you can download a model through Ollama:

```bash
ollama pull qwen2.5:3b
```

The application provides runtime and model management APIs for interacting with supported local models.

**Note:** Model availability, hardware requirements, and licensing depend on the individual model. Check the model's licence before using or distributing it, especially for commercial purposes.

## API Overview

The backend currently exposes these API groups:

| Endpoint | Purpose |
|---|---|
| `/health` | Application health |
| `/health/live` | Liveness check |
| `/health/ready` | Readiness check |
| `/api/v1/health` | Versioned health information |
| `/api/v1/assistant/chat` | Assistant chat |
| `/api/v1/models` | Model catalogue and discovery |
| `/api/v1/installed-models` | Installed model management |
| `/api/v1/runtimes` | Runtime management |
| `/api/v1/runtimes/ollama` | Ollama integration |
| `/api/v1/system/hardware` | Hardware information |
| `/api/v1/system/resources/assess` | Resource assessment |

For detailed request and response schemas, start the backend and visit `/docs`.

### API Examples

Retrieve the local hardware report:

```bash
curl http://127.0.0.1:8000/api/v1/system/hardware
```

Send a message to the local assistant, after Ollama is running and the selected model is installed:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/assistant/chat \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5:3b","message":"Explain what this project does."}'
```

On Windows PowerShell, use `Invoke-RestMethod` or the interactive API documentation at `/docs` if shell quoting differs.

## Development

### Run tests

```bash
uv run pytest
```

### Run linting

```bash
uv run ruff check .
```

### Run type checking

```bash
uv run mypy backend
```

## Quality and Compatibility

Development follows these principles:

- Keep application modules independently testable.
- Validate API inputs and outputs.
- Handle unavailable runtimes gracefully.
- Avoid silently downloading or deleting models.
- Keep local model files outside version control.
- Test changes before merging.
- Verify platform-specific behaviour before claiming cross-platform compatibility.

Resource assessments are advisory, not guarantees. Actual model compatibility depends on the runtime, model architecture, context length, quantisation, drivers, and concurrent workloads.

## Security and Privacy

- Never commit `.env` files or API credentials.
- Keep `.env.example` limited to placeholders and non-secret defaults.
- Do not commit downloaded model files.
- Keep local user data under user control.
- Review third-party model licences before use.
- Treat external model metadata and downloaded content as untrusted input.
- The local Ollama integration is restricted to a loopback address by configuration validation.

## Roadmap

The project will evolve through several development stages:

1. Strengthen the backend and model management foundation.
2. Improve runtime integration and local inference.
3. Build a unified user interface.
4. Introduce advanced model selection and orchestration.
5. Add cloud inference provider integrations.
6. Expand into audio, video, and image AI capabilities.
7. Work toward desktop application support.
8. Improve cross-platform compatibility and release packaging.

The roadmap is subject to change as the project develops.

## Contributing

Contributions, ideas, bug reports, and suggestions are welcome.

Before contributing:

1. Check existing issues.
2. Describe the proposed change.
3. Keep changes focused and testable.
4. Run the relevant tests and lint checks.
5. Document new functionality where appropriate.

Contribution guidelines will be expanded as the project grows.

## Licence

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

Third-party models, libraries, runtimes, and other external assets remain subject to their respective licences and terms.
