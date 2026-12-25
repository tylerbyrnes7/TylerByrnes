
"""Tests for the AI runtime registry."""

from collections.abc import AsyncIterator

import pytest

from backend.app.runtimes.registry import (
    RuntimeAlreadyRegisteredError,
    RuntimeCapabilityError,
    RuntimeNotFoundError,
    RuntimeRegistry,
)


class FakeRuntime:
    """Minimal chat runtime implementation for registry tests."""

    def __init__(self, runtime_id: str) -> None:
        self.runtime_id = runtime_id

    @property
    def capabilities(self) -> frozenset[str]:
        return frozenset({"chat"})

    async def health(self) -> dict[str, object]:
        return {"available": True}

    async def chat(
        self,
        *,
        model: str,
        message: str,
        system: str | None = None,
        temperature: float = 0.7,
    ) -> dict[str, object]:
        return {"model": model, "response": message, "done": True}


class FakeModelManagementRuntime:
    """Minimal model-management runtime without chat support."""

    def __init__(self, runtime_id: str) -> None:
        self.runtime_id = runtime_id

    @property
    def capabilities(self) -> frozenset[str]:
        return frozenset({"model_management"})

    async def health(self) -> dict[str, object]:
        return {"available": True}

    async def list_models(self) -> list[dict[str, object]]:
        return []

    async def show_model(self, model: str) -> dict[str, object]:
        return {"model": model}

    async def pull_model(
        self,
        model: str,
    ) -> AsyncIterator[dict[str, object]]:
        yield {"model": model, "status": "success"}

    async def delete_model(self, model: str) -> None:
        return None


def test_register_and_get_runtime() -> None:
    registry = RuntimeRegistry()
    runtime = FakeRuntime("example")

    registry.register(runtime)

    assert registry.get("example") is runtime


def test_runtime_ids_are_normalized() -> None:
    registry = RuntimeRegistry()
    runtime = FakeRuntime("  Ollama  ")

    registry.register(runtime)

    assert registry.get("OLLAMA") is runtime
    assert registry.list_runtime_ids() == ["ollama"]


def test_duplicate_runtime_registration_is_rejected() -> None:
    registry = RuntimeRegistry()
    registry.register(FakeRuntime("ollama"))

    with pytest.raises(RuntimeAlreadyRegisteredError):
        registry.register(FakeRuntime("OLLAMA"))


def test_missing_runtime_raises_error() -> None:
    registry = RuntimeRegistry()

    with pytest.raises(RuntimeNotFoundError):
        registry.get("missing")


def test_runtime_ids_are_sorted() -> None:
    registry = RuntimeRegistry()
    registry.register(FakeRuntime("zeta"))
    registry.register(FakeRuntime("alpha"))
    registry.register(FakeRuntime("beta"))

    assert registry.list_runtime_ids() == ["alpha", "beta", "zeta"]


def test_empty_runtime_id_is_rejected() -> None:
    registry = RuntimeRegistry()

    with pytest.raises(ValueError, match="cannot be empty"):
        registry.register(FakeRuntime("   "))


def test_get_chat_runtime_returns_chat_capable_runtime() -> None:
    registry = RuntimeRegistry()
    runtime = FakeRuntime("example")
    registry.register(runtime)

    assert registry.get_chat_runtime("example") is runtime


def test_get_model_management_runtime_returns_compatible_runtime() -> None:
    registry = RuntimeRegistry()
    runtime = FakeModelManagementRuntime("example")
    registry.register(runtime)

    assert registry.get_model_management_runtime("example") is runtime


def test_chat_access_rejects_runtime_without_chat_capability() -> None:
    registry = RuntimeRegistry()
    registry.register(FakeModelManagementRuntime("example"))

    with pytest.raises(RuntimeCapabilityError, match="does not support chat"):
        registry.get_chat_runtime("example")


def test_model_management_access_rejects_incompatible_runtime() -> None:
    registry = RuntimeRegistry()
    registry.register(FakeRuntime("example"))

    with pytest.raises(
        RuntimeCapabilityError,
        match="does not support model management",
    ):
        registry.get_model_management_runtime("example")


def test_capability_access_preserves_missing_runtime_error() -> None:
    registry = RuntimeRegistry()

    with pytest.raises(RuntimeNotFoundError):
        registry.get_model_management_runtime("missing")
