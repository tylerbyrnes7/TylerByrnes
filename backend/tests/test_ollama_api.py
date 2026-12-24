"""Tests for the Ollama runtime API."""

from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import pytest_asyncio

import backend.app.runtimes.ollama as ollama_module
from backend.app.config.settings import Settings
from backend.app.main import create_app
from backend.app.runtimes.process_manager import RuntimeProcessError
from backend.app.services.ollama import (
    OllamaResponseError,
    OllamaUnavailableError,
)

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    """Create a test client without requiring a running Ollama server."""

    settings = Settings(
        app_env="testing",
        log_level="WARNING",
        database_enabled=False,
    )
    application = create_app(settings)

    async with application.router.lifespan_context(application):
        transport = httpx.ASGITransport(app=application)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as test_client:
            yield test_client


def install_mock_client(
    monkeypatch: pytest.MonkeyPatch,
    fake_client: Mock,
) -> None:
    """Replace the real Ollama client with a mock."""

    monkeypatch.setattr(
        ollama_module,
        "OllamaClient",
        lambda _: fake_client,
    )


def make_fake_client() -> Mock:
    """Create a mock Ollama client with async service methods."""

    fake_client = Mock()
    fake_client.get_version = AsyncMock(
        return_value={"version": "0.40.25"}
    )
    fake_client.list_models = AsyncMock(
        return_value={"models": []}
    )
    fake_client.show_model = AsyncMock(
        return_value={"details": {"family": "qwen2"}}
    )
    fake_client.delete_model = AsyncMock(return_value={})
    return fake_client


async def test_ollama_runtime_status(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = make_fake_client()
    install_mock_client(monkeypatch, fake_client)

    monkeypatch.setattr(
        ollama_module.RuntimeProcessManager,
        "status",
        AsyncMock(
            return_value={
                "available": True,
                "managed_by_application": False,
                "process_id": None,
            }
        ),
    )

    response = await client.get(
        "/api/v1/runtimes/ollama/status"
    )

    assert response.status_code == 200
    assert response.json() == {
        "runtime": "ollama",
        "available": True,
        "version": "0.40.25",
        "managed_by_application": False,
        "process_id": None,
    }
    fake_client.get_version.assert_awaited_once()


async def test_ollama_runtime_status_when_unavailable(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = make_fake_client()
    fake_client.get_version.side_effect = OllamaUnavailableError()
    install_mock_client(monkeypatch, fake_client)

    response = await client.get(
        "/api/v1/runtimes/ollama/status"
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "The local Ollama runtime is unavailable."
    )


async def test_start_ollama_runtime(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_result = {
        "available": True,
        "managed_by_application": True,
        "process_id": 1234,
        "started": True,
        "executable_path": "D:\\TylerByrnes\\ollama\\ollama.exe",
    }

    start_mock = AsyncMock(return_value=expected_result)

    monkeypatch.setattr(
        ollama_module.RuntimeProcessManager,
        "start",
        start_mock,
    )

    response = await client.post(
        "/api/v1/runtimes/ollama/start"
    )

    assert response.status_code == 200
    assert response.json() == {
        "runtime": "ollama",
        **expected_result,
    }
    start_mock.assert_awaited_once()


async def test_start_ollama_runtime_when_startup_fails(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start_mock = AsyncMock(
        side_effect=RuntimeProcessError(
            "The runtime executable could not be started."
        )
    )

    monkeypatch.setattr(
        ollama_module.RuntimeProcessManager,
        "start",
        start_mock,
    )

    response = await client.post(
        "/api/v1/runtimes/ollama/start"
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "The runtime executable could not be started."
    )
    start_mock.assert_awaited_once()


async def test_stop_ollama_runtime(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_result = {
        "stopped": True,
        "managed_by_application": False,
        "process_id": None,
    }

    stop_mock = AsyncMock(return_value=expected_result)

    monkeypatch.setattr(
        ollama_module.RuntimeProcessManager,
        "stop",
        stop_mock,
    )

    response = await client.post(
        "/api/v1/runtimes/ollama/stop"
    )

    assert response.status_code == 200
    assert response.json() == {
        "runtime": "ollama",
        **expected_result,
    }
    stop_mock.assert_awaited_once()


async def test_stop_ollama_runtime_when_not_managed(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_result = {
        "stopped": False,
        "managed_by_application": False,
        "message": "No application-managed runtime process to stop.",
    }

    stop_mock = AsyncMock(return_value=expected_result)

    monkeypatch.setattr(
        ollama_module.RuntimeProcessManager,
        "stop",
        stop_mock,
    )

    response = await client.post(
        "/api/v1/runtimes/ollama/stop"
    )

    assert response.status_code == 200
    assert response.json() == {
        "runtime": "ollama",
        **expected_result,
    }
    stop_mock.assert_awaited_once()


async def test_list_installed_models(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = [
        {"name": "qwen2.5:3b", "size": 1000},
        {"name": "llama3.2:3b", "size": 2000},
    ]

    fake_client = make_fake_client()
    fake_client.list_models.return_value = {"models": models}
    install_mock_client(monkeypatch, fake_client)

    response = await client.get(
        "/api/v1/runtimes/ollama/models"
    )

    assert response.status_code == 200
    assert response.json() == {
        "runtime": "ollama",
        "total": 2,
        "models": models,
    }
    fake_client.list_models.assert_awaited_once()


async def test_list_installed_models_when_runtime_unavailable(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = make_fake_client()
    fake_client.list_models.side_effect = OllamaUnavailableError()
    install_mock_client(monkeypatch, fake_client)

    response = await client.get(
        "/api/v1/runtimes/ollama/models"
    )

    assert response.status_code == 503


async def test_inspect_installed_model(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = make_fake_client()
    install_mock_client(monkeypatch, fake_client)

    response = await client.get(
        "/api/v1/runtimes/ollama/models/qwen2.5:3b"
    )

    assert response.status_code == 200
    assert response.json() == {
        "runtime": "ollama",
        "model": "qwen2.5:3b",
        "details": {"details": {"family": "qwen2"}},
    }
    fake_client.show_model.assert_awaited_once_with("qwen2.5:3b")


async def test_inspect_model_maps_runtime_response_error(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = make_fake_client()
    fake_client.show_model.side_effect = OllamaResponseError()
    install_mock_client(monkeypatch, fake_client)

    response = await client.get(
        "/api/v1/runtimes/ollama/models/missing-model"
    )

    assert response.status_code == 502


async def test_pull_model_streams_progress(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = make_fake_client()

    async def fake_progress() -> AsyncIterator[dict[str, Any]]:
        yield {"status": "pulling manifest"}
        yield {
            "status": "downloading",
            "completed": 50,
            "total": 100,
        }
        yield {"status": "success"}

    fake_client.pull_model = Mock(return_value=fake_progress())
    install_mock_client(monkeypatch, fake_client)

    response = await client.post(
        "/api/v1/runtimes/ollama/models/pull",
        json={"model": "qwen2.5:3b"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "application/x-ndjson"
    )

    events = [
        line
        for line in response.text.splitlines()
        if line.strip()
    ]

    assert len(events) == 3
    assert '"status":"pulling manifest"' in events[0]
    assert '"completed":50' in events[1]
    assert '"status":"success"' in events[2]

    fake_client.get_version.assert_awaited_once()
    fake_client.pull_model.assert_called_once_with("qwen2.5:3b")


async def test_pull_model_rejects_empty_model_name(
    client: httpx.AsyncClient,
) -> None:
    response = await client.post(
        "/api/v1/runtimes/ollama/models/pull",
        json={"model": ""},
    )

    assert response.status_code == 422


async def test_pull_model_reports_runtime_disconnect(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = make_fake_client()

    async def failing_progress() -> AsyncIterator[dict[str, Any]]:
        raise OllamaUnavailableError()
        yield {}

    fake_client.pull_model = Mock(return_value=failing_progress())
    install_mock_client(monkeypatch, fake_client)

    response = await client.post(
        "/api/v1/runtimes/ollama/models/pull",
        json={"model": "qwen2.5:3b"},
    )

    assert response.status_code == 200
    assert '"event":"error"' in response.text
    assert '"done":true' in response.text


async def test_pull_model_when_runtime_unavailable_before_stream(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = make_fake_client()
    fake_client.get_version.side_effect = OllamaUnavailableError()
    install_mock_client(monkeypatch, fake_client)

    response = await client.post(
        "/api/v1/runtimes/ollama/models/pull",
        json={"model": "qwen2.5:3b"},
    )

    assert response.status_code == 503
    fake_client.pull_model.assert_not_called()


async def test_delete_installed_model(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = make_fake_client()
    install_mock_client(monkeypatch, fake_client)

    response = await client.delete(
        "/api/v1/runtimes/ollama/models/qwen2.5:3b"
    )

    assert response.status_code == 200
    assert response.json() == {
        "runtime": "ollama",
        "model": "qwen2.5:3b",
        "deleted": True,
    }
    fake_client.delete_model.assert_awaited_once_with("qwen2.5:3b")


async def test_delete_model_when_runtime_unavailable(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = make_fake_client()
    fake_client.delete_model.side_effect = OllamaUnavailableError()
    install_mock_client(monkeypatch, fake_client)

    response = await client.delete(
        "/api/v1/runtimes/ollama/models/qwen2.5:3b"
    )

    assert response.status_code == 503
