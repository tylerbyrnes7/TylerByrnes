
"""Tests for the unified installed-model API."""

from collections.abc import AsyncIterator
from typing import Any

from fastapi.testclient import TestClient

from backend.app.config.settings import Settings
from backend.app.main import create_app
from backend.app.runtimes.base import Runtime
from backend.app.runtimes.errors import (
    RuntimeExecutionError,
    RuntimeUnavailableError,
)
from backend.app.runtimes.registry import RuntimeRegistry


class FakeModelRuntime:
    """Fake runtime supporting installed-model management."""

    runtime_id = "fake-runtime"

    def __init__(
        self,
        models: list[dict[str, Any]] | None = None,
        error: Exception | None = None,
        details: dict[str, Any] | None = None,
        show_error: Exception | None = None,
        progress: list[dict[str, Any]] | None = None,
        pull_error: Exception | None = None,
        delete_error: Exception | None = None,
    ) -> None:
        self.models = models or []
        self.error = error
        self.details = details or {"family": "example"}
        self.show_error = show_error
        self.progress = progress or [
            {"status": "pulling manifest"},
            {
                "status": "downloading",
                "completed": 50,
                "total": 100,
            },
            {"status": "success"},
        ]
        self.pull_error = pull_error
        self.delete_error = delete_error

    @property
    def capabilities(self) -> frozenset[str]:
        return frozenset({"model_management", "local_inference"})

    async def health(self) -> dict[str, Any]:
        return {"available": True, "version": "test"}

    async def list_models(self) -> list[dict[str, Any]]:
        if self.error is not None:
            raise self.error

        return self.models

    async def show_model(self, model: str) -> dict[str, Any]:
        if self.show_error is not None:
            raise self.show_error

        return {
            "model": model,
            **self.details,
        }

    async def pull_model(
        self,
        model: str,
    ) -> AsyncIterator[dict[str, Any]]:
        for event in self.progress:
            yield {
                "model": model,
                **event,
            }

        if self.pull_error is not None:
            raise self.pull_error

    async def delete_model(self, model: str) -> None:
        if self.delete_error is not None:
            raise self.delete_error


class FakeChatRuntime:
    """Fake runtime that does not support model management."""

    runtime_id = "fake-chat"

    @property
    def capabilities(self) -> frozenset[str]:
        return frozenset({"chat"})

    async def health(self) -> dict[str, Any]:
        return {"available": True}

    async def chat(
        self,
        *,
        model: str,
        message: str,
        system: str | None = None,
        temperature: float = 0.7,
    ) -> dict[str, Any]:
        return {"model": model, "response": message, "done": True}


def create_test_app(*runtimes: Runtime):
    """Create an application with the supplied test runtimes."""

    app = create_app(Settings())
    registry = RuntimeRegistry()

    for runtime in runtimes:
        registry.register(runtime)

    app.state.runtime_registry = registry

    return app


def test_list_installed_models_returns_models() -> None:
    runtime = FakeModelRuntime(
        models=[
            {
                "runtime_id": "fake-runtime",
                "model_name": "example-model",
                "size_bytes": 1024,
                "modified_at": "2026-12-24T10:00:00Z",
                "digest": "example-digest",
                "details": {"family": "example"},
            }
        ]
    )
    app = create_test_app(runtime)

    with TestClient(app) as client:
        response = client.get("/api/v1/installed-models")

    assert response.status_code == 200
    assert response.json() == {
        "total": 1,
        "items": [
            {
                "runtime_id": "fake-runtime",
                "model_name": "example-model",
                "size_bytes": 1024,
                "modified_at": "2026-12-24T10:00:00Z",
                "digest": "example-digest",
                "details": {"family": "example"},
            }
        ],
    }


def test_list_installed_models_returns_empty_inventory() -> None:
    app = create_test_app(FakeModelRuntime())

    with TestClient(app) as client:
        response = client.get("/api/v1/installed-models")

    assert response.status_code == 200
    assert response.json() == {
        "total": 0,
        "items": [],
    }


def test_list_installed_models_skips_runtimes_without_management() -> None:
    app = create_test_app(
        FakeChatRuntime(),
        FakeModelRuntime(
            models=[
                {
                    "runtime_id": "fake-runtime",
                    "model_name": "example-model",
                }
            ]
        ),
    )

    with TestClient(app) as client:
        response = client.get("/api/v1/installed-models")

    assert response.status_code == 200
    assert response.json()["total"] == 1
    assert response.json()["items"][0]["runtime_id"] == "fake-runtime"


def test_list_installed_models_aggregates_multiple_runtimes() -> None:
    first_runtime = FakeModelRuntime(
        models=[
            {
                "runtime_id": "first",
                "model_name": "model-one",
            }
        ]
    )
    first_runtime.runtime_id = "first"

    second_runtime = FakeModelRuntime(
        models=[
            {
                "runtime_id": "second",
                "model_name": "model-two",
            }
        ]
    )
    second_runtime.runtime_id = "second"

    app = create_test_app(first_runtime, second_runtime)

    with TestClient(app) as client:
        response = client.get("/api/v1/installed-models")

    assert response.status_code == 200
    assert response.json()["total"] == 2
    assert {
        item["model_name"] for item in response.json()["items"]
    } == {"model-one", "model-two"}


def test_list_installed_models_returns_503_when_runtime_unavailable() -> None:
    runtime = FakeModelRuntime(
        error=RuntimeUnavailableError("Runtime unavailable")
    )
    app = create_test_app(runtime)

    with TestClient(app) as client:
        response = client.get("/api/v1/installed-models")

    assert response.status_code == 503
    assert "fake-runtime" in response.json()["detail"]
    assert "inventory could not be completed" in response.json()["detail"]


def test_list_installed_models_returns_502_when_runtime_fails() -> None:
    runtime = FakeModelRuntime(
        error=RuntimeExecutionError("Runtime execution failed")
    )
    app = create_test_app(runtime)

    with TestClient(app) as client:
        response = client.get("/api/v1/installed-models")

    assert response.status_code == 502
    assert "fake-runtime" in response.json()["detail"]


def test_inspect_installed_model_returns_details() -> None:
    runtime = FakeModelRuntime(
        details={
            "family": "qwen2",
            "parameter_size": "3.1B",
            "quantization_level": "Q4_K_M",
        }
    )
    app = create_test_app(runtime)

    with TestClient(app) as client:
        response = client.get(
            "/api/v1/installed-models/fake-runtime/example-model"
        )

    assert response.status_code == 200
    assert response.json() == {
        "runtime_id": "fake-runtime",
        "model_name": "example-model",
        "details": {
            "model": "example-model",
            "family": "qwen2",
            "parameter_size": "3.1B",
            "quantization_level": "Q4_K_M",
        },
    }


def test_inspect_installed_model_returns_404_for_unknown_runtime() -> None:
    app = create_test_app()

    with TestClient(app) as client:
        response = client.get(
            "/api/v1/installed-models/unknown/example-model"
        )

    assert response.status_code == 404


def test_inspect_installed_model_returns_404_for_unsupported_runtime() -> None:
    app = create_test_app(FakeChatRuntime())

    with TestClient(app) as client:
        response = client.get(
            "/api/v1/installed-models/fake-chat/example-model"
        )

    assert response.status_code == 404


def test_inspect_installed_model_returns_503_when_runtime_unavailable() -> None:
    runtime = FakeModelRuntime(
        show_error=RuntimeUnavailableError("Runtime unavailable")
    )
    app = create_test_app(runtime)

    with TestClient(app) as client:
        response = client.get(
            "/api/v1/installed-models/fake-runtime/example-model"
        )

    assert response.status_code == 503


def test_inspect_installed_model_returns_502_when_runtime_fails() -> None:
    runtime = FakeModelRuntime(
        show_error=RuntimeExecutionError("Inspection failed")
    )
    app = create_test_app(runtime)

    with TestClient(app) as client:
        response = client.get(
            "/api/v1/installed-models/fake-runtime/example-model"
        )

    assert response.status_code == 502


def test_pull_installed_model_streams_progress() -> None:
    runtime = FakeModelRuntime()
    app = create_test_app(runtime)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/installed-models/pull",
            json={
                "runtime_id": "fake-runtime",
                "model_name": "example-model",
            },
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "application/x-ndjson"
    )
    assert response.headers["cache-control"] == "no-cache"

    events = [
        line
        for line in response.text.splitlines()
        if line.strip()
    ]

    assert len(events) == 3
    assert '"status":"pulling manifest"' in events[0]
    assert '"completed":50' in events[1]
    assert '"status":"success"' in events[2]


def test_pull_installed_model_returns_404_for_unknown_runtime() -> None:
    app = create_test_app()

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/installed-models/pull",
            json={
                "runtime_id": "unknown",
                "model_name": "example-model",
            },
        )

    assert response.status_code == 404


def test_pull_installed_model_returns_404_for_unsupported_runtime() -> None:
    app = create_test_app(FakeChatRuntime())

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/installed-models/pull",
            json={
                "runtime_id": "fake-chat",
                "model_name": "example-model",
            },
        )

    assert response.status_code == 404


def test_pull_installed_model_reports_runtime_unavailable() -> None:
    runtime = FakeModelRuntime(
        pull_error=RuntimeUnavailableError("Runtime unavailable")
    )
    app = create_test_app(runtime)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/installed-models/pull",
            json={
                "runtime_id": "fake-runtime",
                "model_name": "example-model",
            },
        )

    assert response.status_code == 200
    assert '"event":"error"' in response.text
    assert '"done":true' in response.text
    assert "became unavailable during download" in response.text


def test_pull_installed_model_reports_runtime_execution_error() -> None:
    runtime = FakeModelRuntime(
        pull_error=RuntimeExecutionError("Download failed")
    )
    app = create_test_app(runtime)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/installed-models/pull",
            json={
                "runtime_id": "fake-runtime",
                "model_name": "example-model",
            },
        )

    assert response.status_code == 200
    assert '"event":"error"' in response.text
    assert '"done":true' in response.text
    assert "failed to download" in response.text


def test_pull_installed_model_rejects_empty_model_name() -> None:
    app = create_test_app(FakeModelRuntime())

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/installed-models/pull",
            json={
                "runtime_id": "fake-runtime",
                "model_name": "",
            },
        )

    assert response.status_code == 422


def test_delete_installed_model_returns_success() -> None:
    runtime = FakeModelRuntime()
    app = create_test_app(runtime)

    with TestClient(app) as client:
        response = client.delete(
            "/api/v1/installed-models/fake-runtime/example-model"
        )

    assert response.status_code == 200
    assert response.json() == {
        "runtime_id": "fake-runtime",
        "model_name": "example-model",
        "deleted": True,
    }


def test_delete_installed_model_returns_404_for_unknown_runtime() -> None:
    app = create_test_app()

    with TestClient(app) as client:
        response = client.delete(
            "/api/v1/installed-models/unknown/example-model"
        )

    assert response.status_code == 404


def test_delete_installed_model_returns_404_for_unsupported_runtime() -> None:
    app = create_test_app(FakeChatRuntime())

    with TestClient(app) as client:
        response = client.delete(
            "/api/v1/installed-models/fake-chat/example-model"
        )

    assert response.status_code == 404


def test_delete_installed_model_returns_503_when_runtime_unavailable() -> None:
    runtime = FakeModelRuntime(
        delete_error=RuntimeUnavailableError("Runtime unavailable")
    )
    app = create_test_app(runtime)

    with TestClient(app) as client:
        response = client.delete(
            "/api/v1/installed-models/fake-runtime/example-model"
        )

    assert response.status_code == 503


def test_delete_installed_model_returns_502_when_runtime_fails() -> None:
    runtime = FakeModelRuntime(
        delete_error=RuntimeExecutionError("Deletion failed")
    )
    app = create_test_app(runtime)

    with TestClient(app) as client:
        response = client.delete(
            "/api/v1/installed-models/fake-runtime/example-model"
        )

    assert response.status_code == 502
