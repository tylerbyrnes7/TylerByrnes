"""Asynchronous PostgreSQL connection and session management."""

from typing import Literal

from sqlalchemy import text
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from backend.app.config.settings import Settings

DatabaseAccount = Literal["app", "migrator"]


def build_database_url(
    settings: Settings,
    account: DatabaseAccount = "app",
) -> URL:
    """Build a PostgreSQL URL without exposing or manually encoding passwords."""

    if not settings.database_enabled:
        raise RuntimeError("Database access is disabled in application settings.")

    if account == "app":
        username = settings.db_app_username
        password = settings.db_app_password.get_secret_value()
    else:
        username = settings.db_migrator_username
        password = settings.db_migrator_password.get_secret_value()

    return URL.create(
        drivername="postgresql+asyncpg",
        username=username,
        password=password,
        host=settings.db_host,
        port=settings.db_port,
        database=settings.db_name,
    )


def create_database_engine(
    settings: Settings,
    account: DatabaseAccount = "app",
) -> AsyncEngine:
    """Create an asynchronous SQLAlchemy engine."""

    database_url = build_database_url(settings, account)

    return create_async_engine(
        database_url,
        pool_pre_ping=True,
        echo=False,
    )


def create_session_factory(
    engine: AsyncEngine,
) -> async_sessionmaker[AsyncSession]:
    """Create a reusable asynchronous database session factory."""

    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


async def verify_database_connection(engine: AsyncEngine) -> None:
    """Verify database connectivity using a harmless SQL query."""

    async with engine.connect() as connection:
        await connection.execute(text("SELECT 1"))
