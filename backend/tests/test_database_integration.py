"""Opt-in integration tests against the real PostgreSQL database."""

import os

import pytest
from sqlalchemy import text

from backend.app.config.settings import Settings
from backend.app.database import create_database_engine

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("TYLERBYRNES_RUN_DB_INTEGRATION") != "1",
        reason="Set TYLERBYRNES_RUN_DB_INTEGRATION=1 to run PostgreSQL integration tests.",
    ),
]


@pytest.mark.asyncio
async def test_real_postgresql_connection_and_permissions() -> None:
    """Verify the real database, application account and pgvector extension."""

    settings = Settings()
    engine = create_database_engine(settings, account="app")

    try:
        async with engine.connect() as connection:
            result = await connection.execute(
                text(
                    """
                    SELECT
                        current_database() AS database_name,
                        current_user AS username,
                        has_schema_privilege(
                            current_user,
                            'public',
                            'CREATE'
                        ) AS can_create_in_public,
                        (
                            SELECT extversion
                            FROM pg_extension
                            WHERE extname = 'vector'
                        ) AS vector_version
                    """
                )
            )

            database_info = result.mappings().one()

        assert database_info["database_name"] == settings.db_name
        assert database_info["username"] == settings.db_app_username
        assert database_info["can_create_in_public"] is False
        assert database_info["vector_version"] is not None

    finally:
        await engine.dispose()
