"""Tests for database configuration, connections and session dependencies."""

from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

import backend.app.database.connection as connection_module
from backend.app.config.settings import Settings
from backend.app.database import (
    build_database_url,
    create_database_engine,
    create_session_factory,
)
from backend.app.database.dependencies import get_db_session

pytestmark = pytest.mark.asyncio


def _database_settings() -> Settings:
    """Create isolated settings with database access enabled."""

    return Settings(
        app_env="testing",
        database_enabled=True,
        db_host="127.0.0.1",
        db_port=5432,
        db_name="tylerbyrnes",
        db_app_username="tylerbyrnes_app",
        db_app_password=SecretStr("test-app-password"),
        db_migrator_username="tylerbyrnes_migrator",
        db_migrator_password=SecretStr("test-migrator-password"),
    )


@pytest.mark.parametrize(
    ("account", "expected_username", "expected_password"),
    [
        ("app", "tylerbyrnes_app", "test-app-password"),
        ("migrator", "tylerbyrnes_migrator", "test-migrator-password"),
    ],
)
async def test_build_database_url_uses_correct_account(
    account: str,
    expected_username: str,
    expected_password: str,
) -> None:
    settings = _database_settings()

    database_url = build_database_url(settings, account=account)  # type: ignore[arg-type]

    assert database_url.drivername == "postgresql+asyncpg"
    assert database_url.username == expected_username
    assert database_url.password == expected_password
    assert database_url.host == "127.0.0.1"
    assert database_url.port == 5432
    assert database_url.database == "tylerbyrnes"


async def test_build_database_url_rejects_disabled_database() -> None:
    settings = Settings(
        app_env="testing",
        database_enabled=False,
    )

    with pytest.raises(RuntimeError, match="Database access is disabled"):
        build_database_url(settings)


async def test_create_database_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _database_settings()
    engine = Mock(spec=AsyncEngine)
    engine_creator = Mock(return_value=engine)

    monkeypatch.setattr(
        connection_module,
        "create_async_engine",
        engine_creator,
    )

    result = create_database_engine(settings, account="app")

    assert result is engine
    engine_creator.assert_called_once_with(
        build_database_url(settings, account="app"),
        pool_pre_ping=True,
        echo=False,
    )


async def test_create_session_factory() -> None:
    engine = Mock(spec=AsyncEngine)

    session_factory = create_session_factory(engine)

    assert session_factory.kw["bind"] is engine
    assert session_factory.class_ is AsyncSession
    assert session_factory.kw["expire_on_commit"] is False
    assert session_factory.kw["autoflush"] is False


async def test_get_db_session_yields_and_closes_session() -> None:
    session = Mock(spec=AsyncSession)

    context_manager = AsyncMock()
    context_manager.__aenter__.return_value = session

    session_factory = Mock(return_value=context_manager)

    request = Mock()
    request.app.state.db_session_factory = session_factory

    dependency = get_db_session(request)

    yielded_session = await anext(dependency)

    assert yielded_session is session
    session_factory.assert_called_once_with()

    await dependency.aclose()

    context_manager.__aenter__.assert_awaited_once()
    context_manager.__aexit__.assert_awaited_once()


async def test_get_db_session_rejects_unavailable_database() -> None:
    request = Mock()
    request.app.state.db_session_factory = None

    dependency = get_db_session(request)

    with pytest.raises(HTTPException) as exception:
        await anext(dependency)

    assert exception.value.status_code == 503
    assert exception.value.detail == "Database is unavailable."
