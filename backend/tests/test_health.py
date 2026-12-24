"""Tests for API health and database lifecycle behavior."""

from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import pytest_asyncio
from pydantic import SecretStr
from sqlalchemy.exc import SQLAlchemyError

import backend.app.api.health as health_module
import backend.app.main as main_module
from backend.app.config.settings import Settings
from backend.app.main import create_app

pytestmark = pytest.mark.asyncio


def _database_settings() -> Settings:
    """Create isolated settings with database access enabled."""

    return Settings(
        app_env="testing",
        log_level="WARNING",
        database_enabled=True,
        db_app_password=SecretStr("test-app-password"),
        db_migrator_password=SecretStr("test-migrator-password"),
    )


@pytest_asyncio.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    """Create a test client without requiring a real database."""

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


async def test_root_returns_service_information(
    client: httpx.AsyncClient,
) -> None:
    response = await client.get("/")

    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "TylerByrnes"
    assert body["version"] == "0.1.0"
    assert body["environment"] == "testing"
    assert body["docs"] == "/docs"


@pytest.mark.parametrize(
    ("path", "expected_status"),
    [
        ("/health", "healthy"),
        ("/health/live", "alive"),
        ("/health/ready", "ready"),
        ("/api/v1/health", "healthy"),
    ],
)
async def test_health_endpoints(
    client: httpx.AsyncClient,
    path: str,
    expected_status: str,
) -> None:
    response = await client.get(path)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == expected_status
    assert body["service"] == "TylerByrnes"
    assert body["environment"] == "testing"


async def test_readiness_without_database(
    client: httpx.AsyncClient,
) -> None:
    response = await client.get("/health/ready")

    assert response.status_code == 200
    assert response.json()["checks"] == {
        "application": "available",
    }


async def test_database_startup_and_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _database_settings()

    engine = Mock()
    engine.dispose = AsyncMock()
    session_factory = Mock()
    connection_check = AsyncMock()

    create_engine = Mock(return_value=engine)
    create_factory = Mock(return_value=session_factory)

    monkeypatch.setattr(
        main_module,
        "create_database_engine",
        create_engine,
    )
    monkeypatch.setattr(
        main_module,
        "create_session_factory",
        create_factory,
    )
    monkeypatch.setattr(
        main_module,
        "verify_database_connection",
        connection_check,
    )

    application = create_app(settings)

    async with application.router.lifespan_context(application):
        assert application.state.db_engine is engine
        assert application.state.db_session_factory is session_factory

    create_engine.assert_called_once_with(settings, account="app")
    create_factory.assert_called_once_with(engine)
    connection_check.assert_awaited_once_with(engine)
    engine.dispose.assert_awaited_once()

    assert application.state.db_engine is None
    assert application.state.db_session_factory is None


async def test_database_startup_failure_disposes_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _database_settings()

    engine = Mock()
    engine.dispose = AsyncMock()
    connection_check = AsyncMock(
        side_effect=RuntimeError("database unavailable"),
    )

    monkeypatch.setattr(
        main_module,
        "create_database_engine",
        Mock(return_value=engine),
    )
    monkeypatch.setattr(
        main_module,
        "create_session_factory",
        Mock(return_value=Mock()),
    )
    monkeypatch.setattr(
        main_module,
        "verify_database_connection",
        connection_check,
    )

    application = create_app(settings)

    with pytest.raises(RuntimeError, match="database unavailable"):
        async with application.router.lifespan_context(application):
            pass

    engine.dispose.assert_awaited_once()
    assert application.state.db_engine is None
    assert application.state.db_session_factory is None


async def test_readiness_with_database_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _database_settings()

    engine = Mock()
    engine.dispose = AsyncMock()
    session_factory = Mock()

    monkeypatch.setattr(
        main_module,
        "create_database_engine",
        Mock(return_value=engine),
    )
    monkeypatch.setattr(
        main_module,
        "create_session_factory",
        Mock(return_value=session_factory),
    )
    monkeypatch.setattr(
        main_module,
        "verify_database_connection",
        AsyncMock(),
    )

    readiness_check = AsyncMock()

    monkeypatch.setattr(
        health_module,
        "verify_database_connection",
        readiness_check,
    )

    application = create_app(settings)

    async with application.router.lifespan_context(application):
        transport = httpx.ASGITransport(app=application)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as test_client:
            response = await test_client.get("/health/ready")

        assert response.status_code == 200
        assert response.json()["status"] == "ready"
        assert response.json()["checks"] == {
            "application": "available",
            "database": "available",
        }

    readiness_check.assert_awaited_once_with(engine)
    engine.dispose.assert_awaited_once()


async def test_readiness_with_database_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _database_settings()

    engine = Mock()
    engine.dispose = AsyncMock()

    monkeypatch.setattr(
        main_module,
        "create_database_engine",
        Mock(return_value=engine),
    )
    monkeypatch.setattr(
        main_module,
        "create_session_factory",
        Mock(return_value=Mock()),
    )
    monkeypatch.setattr(
        main_module,
        "verify_database_connection",
        AsyncMock(),
    )

    monkeypatch.setattr(
        health_module,
        "verify_database_connection",
        AsyncMock(
            side_effect=SQLAlchemyError("database unavailable"),
        ),
    )

    application = create_app(settings)

    async with application.router.lifespan_context(application):
        transport = httpx.ASGITransport(app=application)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as test_client:
            response = await test_client.get("/health/ready")

        assert response.status_code == 503
        assert response.json()["detail"] == {
            "status": "not_ready",
            "checks": {
                "application": "available",
                "database": "unavailable",
            },
        }

    engine.dispose.assert_awaited_once()
