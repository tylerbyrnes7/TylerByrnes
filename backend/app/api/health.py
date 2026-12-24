"""Application health and lifecycle endpoints."""

from fastapi import APIRouter, HTTPException, Request
from sqlalchemy.exc import SQLAlchemyError

from backend.app.database import verify_database_connection

router = APIRouter(tags=["health"])
versioned_router = APIRouter(prefix="/api/v1", tags=["health"])


def _application_details(request: Request) -> dict[str, str]:
    settings = request.app.state.settings
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.app_env,
    }


@router.get("/health", summary="Application health")
async def health(request: Request) -> dict[str, object]:
    """Report that the API process can answer requests."""

    return {"status": "healthy", **_application_details(request)}


@router.get("/health/live", summary="Liveness probe")
async def liveness(request: Request) -> dict[str, object]:
    """Report that the application process is alive."""

    return {"status": "alive", **_application_details(request)}


@router.get("/health/ready", summary="Readiness probe")
async def readiness(request: Request) -> dict[str, object]:
    """Report readiness, including database connectivity when enabled."""

    settings = request.app.state.settings
    checks: dict[str, str] = {"application": "available"}

    if settings.database_enabled:
        engine = request.app.state.db_engine

        if engine is None:
            checks["database"] = "unavailable"
            raise HTTPException(
                status_code=503,
                detail={
                    "status": "not_ready",
                    "checks": checks,
                },
            )

        try:
            await verify_database_connection(engine)
            checks["database"] = "available"
        except SQLAlchemyError:
            checks["database"] = "unavailable"
            raise HTTPException(
                status_code=503,
                detail={
                    "status": "not_ready",
                    "checks": checks,
                },
            ) from None

    return {
        "status": "ready",
        "checks": checks,
        **_application_details(request),
    }


@versioned_router.get("/health", summary="Versioned application health")
async def versioned_health(request: Request) -> dict[str, object]:
    """Versioned health endpoint for API clients."""

    return {"status": "healthy", **_application_details(request)}
