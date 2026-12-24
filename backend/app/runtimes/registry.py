
"""Registry for discovering and accessing AI runtime adapters."""

from backend.app.runtimes.base import (
    ChatRuntime,
    ModelManagementRuntime,
    Runtime,
)


class RuntimeAlreadyRegisteredError(ValueError):
    """Raised when a runtime identifier is already registered."""


class RuntimeNotFoundError(LookupError):
    """Raised when a requested runtime is not registered."""


class RuntimeCapabilityError(TypeError):
    """Raised when a runtime does not support a requested capability."""


class RuntimeRegistry:
    """Store and retrieve registered AI runtime adapters."""

    def __init__(self) -> None:
        self._runtimes: dict[str, Runtime] = {}

    def register(self, runtime: Runtime) -> None:
        """Register an AI runtime adapter."""

        runtime_id = runtime.runtime_id.strip().lower()

        if not runtime_id:
            raise ValueError("Runtime identifier cannot be empty.")

        if runtime_id in self._runtimes:
            raise RuntimeAlreadyRegisteredError(
                f"Runtime '{runtime_id}' is already registered."
            )

        self._runtimes[runtime_id] = runtime

    def get(self, runtime_id: str) -> Runtime:
        """Retrieve a registered runtime by identifier."""

        normalized_id = runtime_id.strip().lower()

        try:
            return self._runtimes[normalized_id]
        except KeyError as exc:
            raise RuntimeNotFoundError(
                f"Runtime '{normalized_id}' is not registered."
            ) from exc

    def get_chat_runtime(self, runtime_id: str) -> ChatRuntime:
        """Retrieve a runtime that supports text chat."""

        runtime = self.get(runtime_id)

        if not isinstance(runtime, ChatRuntime):
            raise RuntimeCapabilityError(
                f"Runtime '{runtime.runtime_id}' does not support chat."
            )

        return runtime

    def get_model_management_runtime(
        self,
        runtime_id: str,
    ) -> ModelManagementRuntime:
        """Retrieve a runtime that supports model management."""

        runtime = self.get(runtime_id)

        if not isinstance(runtime, ModelManagementRuntime):
            raise RuntimeCapabilityError(
                f"Runtime '{runtime.runtime_id}' does not support model management."
            )

        return runtime

    def list_runtime_ids(self) -> list[str]:
        """Return registered runtime identifiers."""

        return sorted(self._runtimes)
