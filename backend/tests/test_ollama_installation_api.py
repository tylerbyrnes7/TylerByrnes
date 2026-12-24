"""Tests for the Ollama installation API."""

from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
import pytest_asyncio

import backend.app.runtimes.ollama as ollama_module
from backend.app.config.settings import Settings
from backend.app.main import create_app


@pytest_asyncio.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    """Create a test client without requiring a running Ollama server."""

    application = create_app(
        Settings(
            app_env="testing",
            log_level="WARNING",
            database_enabled=False,
        )
    )

    async with application.router.lifespan_context(application):
        transport = httpx.ASGITransport(app=application)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as test_client:
            yield test_client


@pytest.mark.asyncio
async def test_installation_reports_installed_executable(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    executable = tmp_path / "ollama.exe"
    executable.write_text("test executable")

    monkeypatch.setattr(
        ollama_module,
        "detect_executable",
        lambda _: executable.resolve(),
    )

    response = await client.get(
        "/api/v1/runtimes/ollama/installation"
    )

    assert response.status_code == 200
    assert response.json() == {
        "runtime": "ollama",
        "installed": True,
        "executable_path": str(executable.resolve()),
    }


@pytest.mark.asyncio
async def test_installation_reports_missing_executable(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ollama_module,
        "detect_executable",
        lambda _: None,
    )

    response = await client.get(
        "/api/v1/runtimes/ollama/installation"
    )

    assert response.status_code == 200
    assert response.json() == {
        "runtime": "ollama",
        "installed": False,
        "executable_path": None,
    }
