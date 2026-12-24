# Architecture status

Last reviewed: 2026-12-23

## Approved product requirements

- Global product; not restricted to India or a particular region.
- Windows, Linux and macOS are target desktop operating systems.
- Local-first inference; cloud inference and cloud billing are deferred.
- Free local usage is the initial product model.
- Quality-first optimisation: never silently downgrade model, precision or output quality.
- Hardware-aware execution and honest resource constraints.
- Shared Adaptive AI Engine used by all AI modules.
- Privacy-first processing; user files stay local unless explicitly exported.
- Modular architecture with replaceable local runtime adapters.

## Implemented in this repository

- FastAPI application factory and lifespan.
- Pydantic Settings and local-only Ollama URL validation.
- Optional asynchronous PostgreSQL infrastructure and Alembic environment.
- Health and readiness endpoints.
- Hardware inventory (OS, CPU, RAM, storage, best-effort GPU detection).
- Advisory resource assessment with explicit quality-preservation semantics.
- Local Ollama chat adapter and API endpoint.
- Unit tests for resource assessment and local assistant boundaries.

## Planned, not yet implemented

- Model catalogue and verified model metadata/licence registry.
- Runtime capability probes and actual model loading/unloading.
- GPU backends beyond basic NVIDIA inventory detection.
- Adaptive scheduling, memory budgeting and safe CPU/GPU offloading.
- Frontend and Tauri desktop shell.
- Audio transcription and TTS.
- Video processing and visual understanding.
- Image generation and editing.
- Coding assistant, document analysis and tool execution.
- Import/export, packaging, update system and cross-platform CI.
- Authentication, user profiles and persistent conversation history.

## Architectural layers

1. User interfaces: web and desktop clients.
2. API/application layer: FastAPI routes, validation and orchestration.
3. Adaptive AI Engine: hardware inventory, resource estimates, runtime selection, scheduling and quality policy.
4. Runtime adapters: local Ollama initially; later llama.cpp and task-specific engines.
5. Capability modules: assistant, audio, video, image and coding.
6. Persistence: SQLite for a local desktop MVP may be evaluated; PostgreSQL remains optional for future multi-user/server deployments.

## Non-negotiable quality policy

The system may optimise kernels, batching, caching, memory placement, model loading and supported CPU/GPU offloading. It must not silently replace the selected model, lower precision, shorten context, or change quality settings. If requirements cannot be met, report the constraint and offer explicit user choices. Resource estimates are advisory and must not be presented as guarantees.

## Cross-platform verification policy

Windows, Linux and macOS support is a goal, not yet a verified claim. Each supported release must pass automated CI on all three OS families plus smoke tests on representative CPU-only and GPU systems. GPU memory reporting is best-effort and backend-specific.
