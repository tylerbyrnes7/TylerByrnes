
"""Common interfaces for AI runtime adapters."""

from collections.abc import AsyncIterator
from typing import Any, Protocol, runtime_checkable


class Runtime(Protocol):
    """Common identity and capability information for AI runtimes."""

    @property
    def runtime_id(self) -> str:
        """Return the unique runtime identifier."""
        ...

    @property
    def capabilities(self) -> frozenset[str]:
        """Return the capabilities supported by this runtime."""
        ...

    async def health(self) -> dict[str, Any]:
        """Return runtime availability and version information."""
        ...


@runtime_checkable
class ChatRuntime(Runtime, Protocol):
    """Interface required by runtimes that support text chat."""

    async def chat(
        self,
        *,
        model: str,
        message: str,
        system: str | None = None,
        temperature: float = 0.7,
    ) -> dict[str, Any]:
        """Execute a chat request."""
        ...


@runtime_checkable
class ModelManagementRuntime(Runtime, Protocol):
    """Interface for runtimes that manage installed AI models."""

    async def list_models(self) -> list[dict[str, Any]]:
        """Return models installed in this runtime."""
        ...

    async def show_model(self, model: str) -> dict[str, Any]:
        """Return detailed information about an installed model."""
        ...

    def pull_model(
        self,
        model: str,
    ) -> AsyncIterator[dict[str, Any]]:
        """Download a model and yield progress events."""
        ...

    async def delete_model(self, model: str) -> None:
        """Delete an installed model."""
        ...
