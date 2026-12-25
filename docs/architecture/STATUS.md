# Architecture status

Last reviewed: 2026-12-25

## Product requirements and architectural principles

- Global product; not restricted to India or a particular region.
- Windows, Linux and macOS are target desktop operating systems.
- Local-first inference; cloud inference and cloud billing are deferred.
- Free local usage is the initial product model.
- Quality-first optimisation: never silently downgrade the selected model, precision or output quality.
- Hardware-aware execution and explicit resource constraints.
- A shared Adaptive AI Engine is the intended foundation for all AI modules.
- Privacy-first processing; user files stay local unless explicitly exported.
- Modular architecture with replaceable local runtime adapters.
- Existing open models and replaceable inference providers are preferred over training frontier foundation models.

## Implemented capabilities

### Application foundation

- FastAPI application factory and lifespan management.
- Pydantic-based application settings.
- Local-only Ollama URL validation.
- Optional asynchronous PostgreSQL infrastructure and Alembic environment.
- Health, liveness, readiness and versioned health endpoints.
- Registered API routers for system, assistant, models, installed models and runtimes.

### Hardware inventory and resource assessment

- Operating-system and CPU information.
- System RAM information.
- Best-effort GPU detection, including NVIDIA-specific information where available.
- Physical disk and volume inventory.
- Advisory resource assessment with explicit quality-preservation semantics.
- Explicit resource assessment statuses for memory and GPU constraints.

### Model catalogue and discovery

- Structured model metadata schemas.
- Model catalogue listing, pagination and filtering.
- Model search by query, task, format, family and parameter count.
- Hugging Face public model discovery.
- Hugging Face repository metadata retrieval.
- Metadata normalization, including available model formats, quantization and architecture information where discoverable.
- Model metadata fields for publisher, licence, source, repository and verification status.

Metadata verification is represented in the schema, but a comprehensive automated verification and licence-validation pipeline is not yet established.

### Model resource estimation and compatibility

- Model weight-memory estimation.
- KV-cache memory estimation when architecture metadata is available.
- Runtime memory overhead allowances.
- CPU, GPU and hybrid execution estimates.
- Configurable RAM and VRAM reserves.
- Advisory model compatibility assessment using detected hardware.
- Compatibility results include status, estimated resources, reasons and warnings.

Compatibility estimates are approximate and are not guarantees that a model will execute successfully.

### Installed model management

- Installed model listing and inspection.
- Model download/pull operations.
- Streaming download progress.
- Model deletion.
- Separation between catalogue metadata and installed model inventory.

### Runtime abstraction and management

- Runtime protocols for health checks, chat and model management.
- Runtime registry with capability-aware lookup.
- Runtime registration and discovery.
- Generic runtime health and model-management APIs.
- Runtime model inspection, pull and deletion operations.
- Streaming progress events for model downloads.

### Ollama integration

- Ollama runtime adapter.
- Chat execution through the runtime abstraction.
- Runtime health and status checks.
- Application-managed Ollama process startup and shutdown.
- Ollama model listing, inspection, download and deletion.
- Ollama installation and executable detection.
- Project-local runtime and model storage configuration.

### Assistant

- Provider-independent assistant API boundary.
- Chat request and response schemas.
- Runtime-registry-based chat execution.
- Ollama-backed chat implementation.
- Explicit error handling for unavailable runtimes and failed execution.

The current assistant chat endpoint selects the registered `ollama` runtime. Multi-provider selection and advanced assistant orchestration remain future work.

## Partially implemented capabilities

- **Adaptive AI Engine:** hardware detection, resource estimation and compatibility assessment exist. Centralised adaptive scheduling and execution orchestration are not complete.
- **Model metadata verification:** verification states and source fields exist. Comprehensive provenance, revision and licence verification workflows remain incomplete.
- **Runtime capability management:** runtime protocols and capability-aware registry exist. Automated capability probing and comprehensive backend capability negotiation remain incomplete.
- **Execution strategies:** CPU, GPU and hybrid resource estimates exist. Generalised execution planning, automatic offloading and runtime-specific enforcement are not complete.
- **Runtime lifecycle:** Ollama process management exists. A fully generalised lifecycle manager for multiple runtime backends is not complete.
- **Persistence:** PostgreSQL infrastructure and Alembic environment exist. Complete application persistence and conversation-history workflows are not established.

## Planned capabilities

### Adaptive AI Engine

- Centralised model and runtime selection.
- Hardware-aware execution planning.
- Memory budgeting and runtime-specific resource enforcement.
- Safe CPU/GPU offloading.
- Model loading and unloading coordination.
- Scheduling, concurrency and resource monitoring.
- Shared execution interfaces for all capability modules.

### Additional inference backends

- llama.cpp integration.
- Additional local inference engines.
- Task-specific audio, image and video runtimes.
- Runtime-specific capability and performance testing.

### AI capability modules

- Audio transcription and speech-to-text.
- Text-to-speech and audio generation.
- Video processing and visual understanding.
- Image generation and editing.
- Coding assistant.
- Document analysis and retrieval.
- Tool execution and advanced reasoning workflows.
- Embeddings and related retrieval capabilities.

Model task categories in the metadata schema describe intended support; they do not mean these capability modules are already implemented.

### User interfaces and desktop application

- Web frontend.
- Tauri desktop shell.
- Model discovery and management interface.
- Runtime management interface.
- Chat and task-specific user experiences.
- Hardware and resource visibility.

### Product and distribution

- Import and export workflows.
- Application packaging and installation.
- Update and migration system.
- Cross-platform release automation.
- Authentication and user profiles where required.
- Persistent conversation history.

## Deferred capabilities

- Platform-funded cloud inference.
- Cloud usage billing and subscriptions.
- Multi-user hosted inference infrastructure.
- Cloud account and API-key management.

Cloud integration must preserve transparent cost attribution and explicit user control.

## Current API surface

| API area | Current capabilities |
|---|---|
| Health | Health, liveness, readiness and versioned health |
| Assistant | Ollama-backed chat |
| Models | Catalogue, search, Hugging Face discovery, metadata normalization and compatibility assessment |
| Installed models | Listing, inspection, pull with progress and deletion |
| Runtimes | Runtime listing, health, model inspection, pull and deletion |
| Ollama | Status, start, stop, model operations and installation information |
| System | Hardware inventory and resource assessment |

The API surface is implemented in the backend and registered through the FastAPI application. API availability does not imply that every future product workflow or frontend is complete.

## Architectural layers

1. **User interfaces:** planned web and desktop clients.
2. **API/application layer:** FastAPI routes, validation and orchestration.
3. **Adaptive AI Engine:** hardware inventory and resource assessment are implemented; runtime selection, scheduling and shared execution policy remain under development.
4. **Runtime adapters:** Ollama is implemented; additional local and task-specific runtimes are planned.
5. **Capability modules:** assistant chat is implemented; audio, video, image, coding and document modules are planned.
6. **Persistence:** optional PostgreSQL infrastructure and Alembic environment exist. SQLite may be evaluated for a local desktop MVP; PostgreSQL remains an option for future multi-user/server deployments.

## Non-negotiable quality policy

The system may optimise kernels, batching, caching, memory placement, model loading and supported CPU/GPU offloading.

It must not silently replace the selected model, lower precision, shorten context or change quality settings.

If requirements cannot be met, report the constraint and offer explicit user choices.

Resource estimates are advisory and must not be presented as guarantees. Actual execution must be validated by the selected runtime.

## Privacy and local-first policy

- Local inference is the initial product priority.
- User files must remain local unless explicitly exported or a clearly disclosed external service is selected.
- External model discovery may communicate with public model services such as Hugging Face.
- Future cloud features must clearly disclose data handling, provider usage and costs.
- Local runtime and model storage must remain separate from version-controlled source code.

## Cross-platform verification policy

Windows, Linux and macOS support is a goal, not yet a verified claim.

Each supported release must pass automated CI on all three operating-system families, together with smoke tests on representative CPU-only and GPU systems.

GPU memory reporting is best-effort and backend-specific.

## Development quality gates

Before a change is considered ready for integration:

- Relevant automated tests must pass.
- Ruff checks must pass.
- Mypy checks must pass.
- Configuration and security boundaries must be reviewed.
- Documentation must reflect actual implementation rather than intended future behaviour.
