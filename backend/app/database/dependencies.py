"""FastAPI dependencies for database session management."""

from collections.abc import AsyncGenerator

from fastapi import HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession


async def get_db_session(request: Request) -> AsyncGenerator[AsyncSession]:
    """Provide an application database session to an API request."""

    session_factory = request.app.state.db_session_factory

    if session_factory is None:
        raise HTTPException(
            status_code=503,
            detail="Database is unavailable.",
        )

    async with session_factory() as session:
        yield session
