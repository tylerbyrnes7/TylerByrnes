"""Tests for the generic runtime management API."""

from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from backend.app.config.settings import Settings
from backend.app.main import create_app
from backend.app.runtimes.errors import (
    RuntimeExecutionError,
    RuntimeUnavailableError,
)
from backend.app.runtimes.registry import RuntimeRegistry


class FakeModelRuntime:
    """Test runtime implementing the model-management interface."""

    runtime_id = "test-runtime"
    capabilities = frozenset({"model_management"})

    def __init__(self) -> None:
        self.deleted_models: list[str] = []

    async def health(self) -> dict[str, Any]:
        return {
            "runtime": self.runtime_id,
            "available": True,
            "version": "1.0",
        }

    async def list_models(self) -> list[dict[str, Any]]:
        return [
            {
                "model_name": "test-model",
                "size_bytes": 1024,
            }
        ]

    async def show_model(self, model: str) -> dict[str, Any]:
        return {
            "name": model,
            "parameters": "1B",
        }

    def pull_model(self, model: str) -> AsyncIterator[dict[str, Any]]:
        async def events() -> AsyncIterator[dict[str, Any]]:
            yield {
                "status": "downloading",
                "model": model,
            }
            yield {
                "status": "success",
                "model": model,
                "done": True,
            }

        return events()

    async def delete_model(self, model: str) -> None:
        self.deleted_models.append(model)


class FakeBasicRuntime:
    """Test runtime without model-management capability."""

    runtime_id = "basic-runtime"
    capabilities = frozenset({"chat"})

    async def health(self) -> dict[str, Any]:
        return {
            "runtime": self.runtime_id,
            "available": True,
            "version": "1.0",
        }


def register_fake_runtime(app):
    """Register and return a fake model-management runtime."""

    runtime = FakeModelRuntime()
    app.state.runtime_registry.register(runtime)
    return runtime


def test_list_runtimes_returns_registered_runtimes() -> None:
    app = create_app(Settings())

    with TestClient(app) as client:
        response = client.get("/api/v1/runtimes")

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 1
    assert data["items"] == [
        {
            "runtime_id": "ollama",
            "capabilities": [
                "chat",
                "local_inference",
                "model_management",
            ],
        }
    ]


def test_list_runtimes_returns_empty_list_when_none_registered() -> None:
    app = create_app(Settings())
    app.state.runtime_registry = RuntimeRegistry()

    with TestClient(app) as client:
        response = client.get("/api/v1/runtimes")

    assert response.status_code == 200
    assert response.json() == {
        "total": 0,
        "items": [],
    }


def test_runtime_health_returns_available_status(
    monkeypatch,
) -> None:
    app = create_app(Settings())
    runtime = app.state.runtime_registry.get("ollama")

    monkeypatch.setattr(
        runtime,
        "health",
        AsyncMock(
            return_value={
                "runtime": "ollama",
                "available": True,
                "version": "0.40.25",
            }
        ),
    )

    with TestClient(app) as client:
        response = client.get("/api/v1/runtimes/ollama/health")

    assert response.status_code == 200
    assert response.json() == {
        "runtime_id": "ollama",
        "available": True,
        "version": "0.40.25",
    }


def test_runtime_health_returns_unavailable_status(
    monkeypatch,
) -> None:
    app = create_app(Settings())
    runtime = app.state.runtime_registry.get("ollama")

    monkeypatch.setattr(
        runtime,
        "health",
        AsyncMock(side_effect=RuntimeUnavailableError()),
    )

    with TestClient(app) as client:
        response = client.get("/api/v1/runtimes/ollama/health")

    assert response.status_code == 200
    assert response.json() == {
        "runtime_id": "ollama",
        "available": False,
        "version": None,
    }


def test_runtime_health_returns_404_for_unknown_runtime() -> None:
    app = create_app(Settings())

    with TestClient(app) as client:
        response = client.get("/api/v1/runtimes/unknown/health")

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Runtime 'unknown' is not registered."
    )


def test_generic_api_lists_runtime_models() -> None:
    app = create_app(Settings())
    register_fake_runtime(app)

    with TestClient(app) as client:
        response = client.get(
            "/api/v1/runtimes/test-runtime/models"
        )

    assert response.status_code == 200
    assert response.json() == {
        "runtime": "test-runtime",
        "total": 1,
        "models": [
            {
                "model_name": "test-model",
                "size_bytes": 1024,
            }
        ],
    }


def test_generic_api_inspects_runtime_model() -> None:
    app = create_app(Settings())
    register_fake_runtime(app)

    with TestClient(app) as client:
        response = client.get(
            "/api/v1/runtimes/test-runtime/models/test-model"
        )

    assert response.status_code == 200
    assert response.json() == {
        "runtime": "test-runtime",
        "model": "test-model",
        "details": {
            "name": "test-model",
            "parameters": "1B",
        },
    }


def test_generic_api_streams_model_download_progress() -> None:
    app = create_app(Settings())
    register_fake_runtime(app)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/runtimes/test-runtime/models/pull",
            json={"model": "test-model"},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "application/x-ndjson"
    )
    assert response.text.splitlines() == [
        '{"status":"downloading","model":"test-model"}',
        '{"status":"success","model":"test-model","done":true}',
    ]


def test_generic_api_deletes_runtime_model() -> None:
    app = create_app(Settings())
    runtime = register_fake_runtime(app)

    with TestClient(app) as client:
        response = client.delete(
            "/api/v1/runtimes/test-runtime/models/test-model"
        )

    assert response.status_code == 200
    assert response.json() == {
        "runtime": "test-runtime",
        "model": "test-model",
        "deleted": True,
    }
    assert runtime.deleted_models == ["test-model"]


def test_generic_api_returns_404_for_unknown_runtime() -> None:
    app = create_app(Settings())

    with TestClient(app) as client:
        response = client.get(
            "/api/v1/runtimes/unknown/models"
        )

    assert response.status_code == 404


def test_generic_api_returns_501_without_model_management() -> None:
    app = create_app(Settings())
    app.state.runtime_registry.register(FakeBasicRuntime())

    with TestClient(app) as client:
        response = client.get(
            "/api/v1/runtimes/basic-runtime/models"
        )

    assert response.status_code == 501


def test_generic_api_returns_503_when_runtime_is_unavailable(
    monkeypatch,
) -> None:
    app = create_app(Settings())
    runtime = register_fake_runtime(app)

    monkeypatch.setattr(
        runtime,
        "list_models",
        AsyncMock(side_effect=RuntimeUnavailableError()),
    )

    with TestClient(app) as client:
        response = client.get(
            "/api/v1/runtimes/test-runtime/models"
        )

    assert response.status_code == 503


def test_generic_api_returns_502_when_runtime_operation_fails(
    monkeypatch,
) -> None:
    app = create_app(Settings())
    runtime = register_fake_runtime(app)

    monkeypatch.setattr(
        runtime,
        "list_models",
        AsyncMock(side_effect=RuntimeExecutionError()),
    )

    with TestClient(app) as client:
        response = client.get(
            "/api/v1/runtimes/test-runtime/models"
        )

    assert response.status_code == 502
