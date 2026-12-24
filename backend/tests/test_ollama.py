
"""Tests for the local Ollama HTTP service."""

from collections.abc import AsyncIterator
from typing import Any, ClassVar, Self

import httpx
import pytest

from backend.app.services.ollama import (
    OllamaClient,
    OllamaResponseError,
    OllamaUnavailableError,
)


class FakeResponse:
    """Mock HTTP response."""

    def __init__(
        self,
        payload: dict[str, Any],
        *,
        status_code: int = 200,
    ) -> None:
        self.payload = payload
        self.status_code = status_code
        self.is_error = status_code >= 400

    def json(self) -> dict[str, Any]:
        return self.payload


class FakeAsyncClient:
    """Mock async HTTP client."""

    responses: ClassVar[list[FakeResponse]] = []
    requests: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, **_: Any) -> None:
        pass

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def request(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
    ) -> FakeResponse:
        self.requests.append(
            {
                "method": method,
                "url": url,
                "json": json,
            }
        )
        return self.responses.pop(0)


@pytest.fixture
def fake_http(monkeypatch: pytest.MonkeyPatch) -> type[FakeAsyncClient]:
    """Install a fresh mock HTTP client for each test."""

    FakeAsyncClient.responses = []
    FakeAsyncClient.requests = []

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    return FakeAsyncClient


@pytest.mark.asyncio
async def test_get_version(
    fake_http: type[FakeAsyncClient],
) -> None:
    fake_http.responses.append(
        FakeResponse({"version": "0.40.25"})
    )

    result = await OllamaClient(
        "http://127.0.0.1:11434"
    ).get_version()

    assert result["version"] == "0.40.25"
    assert fake_http.requests[0]["method"] == "GET"
    assert fake_http.requests[0]["url"].endswith("/api/version")


@pytest.mark.asyncio
async def test_list_models(
    fake_http: type[FakeAsyncClient],
) -> None:
    models = [{"name": "qwen2.5:3b", "size": 1000}]
    fake_http.responses.append(
        FakeResponse({"models": models})
    )

    result = await OllamaClient(
        "http://127.0.0.1:11434"
    ).list_models()

    assert result["models"] == models
    assert fake_http.requests[0]["url"].endswith("/api/tags")


@pytest.mark.asyncio
async def test_list_models_rejects_invalid_response(
    fake_http: type[FakeAsyncClient],
) -> None:
    fake_http.responses.append(
        FakeResponse({"models": "invalid"})
    )

    with pytest.raises(OllamaResponseError):
        await OllamaClient(
            "http://127.0.0.1:11434"
        ).list_models()


@pytest.mark.asyncio
async def test_show_model(
    fake_http: type[FakeAsyncClient],
) -> None:
    fake_http.responses.append(
        FakeResponse({"details": {"family": "qwen2"}})
    )

    result = await OllamaClient(
        "http://127.0.0.1:11434"
    ).show_model("qwen2.5:3b")

    assert result["details"]["family"] == "qwen2"
    assert fake_http.requests[0]["method"] == "POST"
    assert fake_http.requests[0]["json"] == {
        "model": "qwen2.5:3b"
    }


@pytest.mark.asyncio
async def test_delete_model(
    fake_http: type[FakeAsyncClient],
) -> None:
    fake_http.responses.append(FakeResponse({}))

    await OllamaClient(
        "http://127.0.0.1:11434"
    ).delete_model("qwen2.5:3b")

    assert fake_http.requests[0]["method"] == "DELETE"
    assert fake_http.requests[0]["url"].endswith("/api/delete")
    assert fake_http.requests[0]["json"] == {
        "model": "qwen2.5:3b"
    }


@pytest.mark.asyncio
async def test_request_maps_http_errors(
    fake_http: type[FakeAsyncClient],
) -> None:
    fake_http.responses.append(
        FakeResponse({"error": "not found"}, status_code=404)
    )

    with pytest.raises(OllamaResponseError):
        await OllamaClient(
            "http://127.0.0.1:11434"
        ).get_version()


@pytest.mark.asyncio
async def test_request_maps_connection_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingAsyncClient:
        def __init__(self, **_: Any) -> None:
            pass

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def request(
            self,
            method: str,
            url: str,
            *,
            json: dict[str, Any] | None = None,
        ) -> None:
            request = httpx.Request(method, url)
            raise httpx.ConnectError(
                "connection refused",
                request=request,
            )

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        FailingAsyncClient,
    )

    with pytest.raises(OllamaUnavailableError):
        await OllamaClient(
            "http://127.0.0.1:11434"
        ).get_version()


@pytest.mark.asyncio
async def test_pull_model_streams_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class FakeStreamResponse:
        is_error = False

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def aiter_lines(self) -> AsyncIterator[str]:
            yield '{"status":"downloading","completed":50}'
            yield ""
            yield '{"status":"success"}'

    class FakeAsyncClient:
        def __init__(self, **_: Any) -> None:
            pass

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        def stream(
            self,
            method: str,
            url: str,
            json: dict[str, Any],
        ) -> FakeStreamResponse:
            captured["method"] = method
            captured["url"] = url
            captured["json"] = json
            return FakeStreamResponse()

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        FakeAsyncClient,
    )

    client = OllamaClient("http://127.0.0.1:11434")

    events = [
        event
        async for event in client.pull_model("qwen2.5:3b")
    ]

    assert events == [
        {"status": "downloading", "completed": 50},
        {"status": "success"},
    ]
    assert captured["method"] == "POST"
    assert captured["url"].endswith("/api/pull")
    assert captured["json"] == {
        "model": "qwen2.5:3b",
        "stream": True,
    }


@pytest.mark.asyncio
async def test_pull_model_rejects_invalid_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeStreamResponse:
        is_error = False

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def aiter_lines(self) -> AsyncIterator[str]:
            yield "not valid JSON"

    class FakeAsyncClient:
        def __init__(self, **_: Any) -> None:
            pass

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        def stream(self, *_: Any, **__: Any) -> FakeStreamResponse:
            return FakeStreamResponse()

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        FakeAsyncClient,
    )

    client = OllamaClient("http://127.0.0.1:11434")

    with pytest.raises(OllamaResponseError):
        async for _ in client.pull_model("qwen2.5:3b"):
            pass
