
"""Tests for the Ollama runtime adapter."""

from unittest.mock import AsyncMock

import pytest

from backend.app.runtimes.errors import (
    RuntimeExecutionError,
    RuntimeUnavailableError,
)
from backend.app.runtimes.ollama_adapter import OllamaAdapter
from backend.app.services.ollama import (
    OllamaClient,
    OllamaResponseError,
    OllamaUnavailableError,
)


@pytest.fixture
def ollama_client() -> AsyncMock:
    """Create a mocked Ollama client."""

    return AsyncMock(spec=OllamaClient)


@pytest.fixture
def adapter(ollama_client: AsyncMock) -> OllamaAdapter:
    """Create an adapter using the mocked Ollama client."""

    return OllamaAdapter(ollama_client)


@pytest.mark.asyncio
async def test_health_returns_runtime_version(
    adapter: OllamaAdapter,
    ollama_client: AsyncMock,
) -> None:
    ollama_client.get_version.return_value = {"version": "0.40.25"}

    result = await adapter.health()

    assert result == {
        "runtime": "ollama",
        "available": True,
        "version": "0.40.25",
    }
    ollama_client.get_version.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_health_maps_unavailable_error(
    adapter: OllamaAdapter,
    ollama_client: AsyncMock,
) -> None:
    ollama_client.get_version.side_effect = OllamaUnavailableError(
        "Connection refused"
    )

    with pytest.raises(RuntimeUnavailableError):
        await adapter.health()


@pytest.mark.asyncio
async def test_health_maps_response_error(
    adapter: OllamaAdapter,
    ollama_client: AsyncMock,
) -> None:
    ollama_client.get_version.side_effect = OllamaResponseError(
        "Invalid response"
    )

    with pytest.raises(RuntimeExecutionError):
        await adapter.health()


@pytest.mark.asyncio
async def test_chat_forwards_request(
    adapter: OllamaAdapter,
    ollama_client: AsyncMock,
) -> None:
    expected = {
        "model": "qwen2.5:3b",
        "response": "Hello!",
        "done": True,
        "total_duration": 1000,
    }
    ollama_client.chat.return_value = expected

    result = await adapter.chat(
        model="qwen2.5:3b",
        message="Hello",
        system="Be helpful",
        temperature=0.5,
    )

    assert result == expected
    ollama_client.chat.assert_awaited_once_with(
        model="qwen2.5:3b",
        message="Hello",
        system="Be helpful",
        temperature=0.5,
    )


@pytest.mark.asyncio
async def test_chat_maps_unavailable_error(
    adapter: OllamaAdapter,
    ollama_client: AsyncMock,
) -> None:
    ollama_client.chat.side_effect = OllamaUnavailableError(
        "Connection refused"
    )

    with pytest.raises(RuntimeUnavailableError):
        await adapter.chat(model="qwen2.5:3b", message="Hello")


@pytest.mark.asyncio
async def test_chat_maps_response_error(
    adapter: OllamaAdapter,
    ollama_client: AsyncMock,
) -> None:
    ollama_client.chat.side_effect = OllamaResponseError("Invalid response")

    with pytest.raises(RuntimeExecutionError):
        await adapter.chat(model="qwen2.5:3b", message="Hello")


@pytest.mark.asyncio
async def test_list_models_normalizes_ollama_records(
    adapter: OllamaAdapter,
    ollama_client: AsyncMock,
) -> None:
    ollama_client.list_models.return_value = {
        "models": [
            {
                "name": "qwen2.5:3b",
                "size": 2_000_000_000,
                "modified_at": "2026-12-24T10:00:00Z",
                "digest": "sha256:example",
                "details": {
                    "format": "gguf",
                    "family": "qwen2",
                    "parameter_size": "3B",
                    "quantization_level": "Q4_K_M",
                },
            }
        ]
    }

    result = await adapter.list_models()

    assert result == [
        {
            "runtime_id": "ollama",
            "model_name": "qwen2.5:3b",
            "size_bytes": 2_000_000_000,
            "modified_at": "2026-12-24T10:00:00Z",
            "digest": "sha256:example",
            "details": {
                "format": "gguf",
                "family": "qwen2",
                "parameter_size": "3B",
                "quantization_level": "Q4_K_M",
            },
        }
    ]


@pytest.mark.asyncio
async def test_list_models_handles_missing_optional_fields(
    adapter: OllamaAdapter,
    ollama_client: AsyncMock,
) -> None:
    ollama_client.list_models.return_value = {
        "models": [{"name": "example:latest"}]
    }

    result = await adapter.list_models()

    assert result == [
        {
            "runtime_id": "ollama",
            "model_name": "example:latest",
            "size_bytes": None,
            "modified_at": None,
            "digest": None,
            "details": {},
        }
    ]


@pytest.mark.asyncio
async def test_list_models_rejects_invalid_model_record(
    adapter: OllamaAdapter,
    ollama_client: AsyncMock,
) -> None:
    ollama_client.list_models.return_value = {
        "models": [{"size": 100}]
    }

    with pytest.raises(RuntimeExecutionError):
        await adapter.list_models()


@pytest.mark.asyncio
async def test_list_models_maps_unavailable_error(
    adapter: OllamaAdapter,
    ollama_client: AsyncMock,
) -> None:
    ollama_client.list_models.side_effect = OllamaUnavailableError(
        "Connection refused"
    )

    with pytest.raises(RuntimeUnavailableError):
        await adapter.list_models()


@pytest.mark.asyncio
async def test_list_models_maps_response_error(
    adapter: OllamaAdapter,
    ollama_client: AsyncMock,
) -> None:
    ollama_client.list_models.side_effect = OllamaResponseError(
        "Invalid response"
    )

    with pytest.raises(RuntimeExecutionError):
        await adapter.list_models()
