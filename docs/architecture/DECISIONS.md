# Architecture decisions

## ADR-001: Local-first MVP

Decision: run inference on the user's computer for the initial release. Cloud inference, hosted GPUs and platform-paid inference are deferred.

Reason: the project is bootstrapped and must not incur per-user inference costs at the start. A local runtime adapter keeps the initial product usable without a hosted AI bill.

## ADR-002: Quality-first resource management

Decision: resource optimisation must not silently downgrade the selected model or quality settings.

Reason: users should understand trade-offs. If the selected model cannot run, report the hardware constraint and offer explicit alternatives. Optimisation techniques can improve memory and speed, but cannot remove physical hardware limits.

## ADR-003: Cross-platform architecture

Decision: keep the core backend in Python and isolate OS-specific hardware detection/runtime integration behind adapters. Windows, Linux and macOS are target platforms.

Reason: operating-system-specific features should not leak into AI capability modules. Support remains unverified until automated and device-level testing is complete.

## ADR-004: Local Ollama as the first assistant runtime

Decision: integrate with a locally running Ollama service through its loopback HTTP API.

Reason: it provides a simple first local chat integration while keeping inference on-device. The adapter is replaceable; it is not the final model-routing architecture.

## ADR-005: PostgreSQL remains optional

Decision: disable database use by default for the first local MVP.

Reason: local assistant and hardware inventory do not require a database. PostgreSQL infrastructure is preserved for later multi-user or server use.
