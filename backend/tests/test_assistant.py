
"""Tests for the local assistant API boundary."""

from typing import Self
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import HTTPException

from backend.app.assistant.api import chat
from backend.app.assistant.schemas import ChatRequest
from backend.app.config.settings import Settings
from backend.app.runtimes.errors import (
    RuntimeExecutionError,
    RuntimeUnavailableError,
)
from backend.app.runtimes.registry import RuntimeRegistry
from backend.app.services.ollama import OllamaClient


class FakeRuntime:
    """Fake chat runtime for assistant API tests."""

    runtime_id = "ollama"
    capabilities = frozenset({"chat"})

    def __init__(self, chat_mock: AsyncMock) -> None:
        self.chat_mock = chat_mock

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
        return await self.chat_mock(
            model=model,
            message=message,
            system=system,
            temperature=temperature,
        )


def create_test_request(runtime: FakeRuntime) -> object:
    """Create a minimal request with a registered fake runtime."""

    registry = RuntimeRegistry()
    registry.register(runtime)

    class State:
        settings = Settings()
        runtime_registry = registry

    class App:
        state = State()

    class FakeRequest:
        app = App()

    return FakeRequest()


def test_settings_reject_non_loopback_ollama_url() -> None:
    with pytest.raises(ValueError, match="loopback"):
        Settings(local_ollama_base_url="https://example.com")


@pytest.mark.asyncio
async def test_ollama_client_sends_local_chat_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeResponse:
        is_error = False

        @staticmethod
        def json() -> dict[str, object]:
            return {
                "model": "tiny-local-model",
                "message": {"content": "Hello from a local model."},
                "done": True,
            }

    class FakeAsyncClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(
            self,
            url: str,
            json: dict[str, object],
        ) -> FakeResponse:
            captured["url"] = url
            captured["json"] = json
            return FakeResponse()

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    result = await OllamaClient("http://127.0.0.1:11434").chat(
        model="tiny-local-model",
        message="Hello",
        system="Be concise",
    )

    assert result["response"] == "Hello from a local model."
    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    assert captured["json"]["stream"] is False  # type: ignore[index]


@pytest.mark.asyncio
async def test_assistant_api_maps_unavailable_runtime_to_503() -> None:
    fake_chat = AsyncMock(side_effect=RuntimeUnavailableError())
    runtime = FakeRuntime(fake_chat)

    with pytest.raises(HTTPException) as error:
        await chat(
            create_test_request(runtime),  # type: ignore[arg-type]
            ChatRequest(model="missing", message="Hi"),
        )

    assert error.value.status_code == 503


@pytest.mark.asyncio
async def test_assistant_api_maps_execution_error_to_502() -> None:
    fake_chat = AsyncMock(
        side_effect=RuntimeExecutionError("Model execution failed.")
    )
    runtime = FakeRuntime(fake_chat)

    with pytest.raises(HTTPException) as error:
        await chat(
            create_test_request(runtime),  # type: ignore[arg-type]
            ChatRequest(model="test-model", message="Hi"),
        )

    assert error.value.status_code == 502
    assert error.value.detail == "Model execution failed."


@pytest.mark.asyncio
async def test_assistant_api_maps_missing_runtime_to_503() -> None:
    registry = RuntimeRegistry()

    class State:
        settings = Settings()
        runtime_registry = registry

    class App:
        state = State()

    class FakeRequest:
        app = App()

    with pytest.raises(HTTPException) as error:
        await chat(
            FakeRequest(),  # type: ignore[arg-type]
            ChatRequest(model="test-model", message="Hi"),
        )

    assert error.value.status_code == 503
