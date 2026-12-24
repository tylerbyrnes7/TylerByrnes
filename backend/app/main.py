"""FastAPI application factory and ASGI entry point."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI

from backend.app.api.health import router as health_router
from backend.app.api.health import versioned_router
from backend.app.assistant.api import router as assistant_router
from backend.app.config.settings import Settings, get_settings
from backend.app.database import (
    create_database_engine,
    create_session_factory,
    verify_database_connection,
)
from backend.app.logging.setup import configure_logging
from backend.app.models.api import router as models_router
from backend.app.models.installed_api import router as installed_models_router
from backend.app.runtimes.api import router as runtimes_router
from backend.app.runtimes.ollama import router as ollama_runtime_router
from backend.app.runtimes.ollama_adapter import create_ollama_adapter
from backend.app.runtimes.process_manager import RuntimeProcessManager
from backend.app.runtimes.registry import RuntimeRegistry
from backend.app.system.api import router as system_router

logger = structlog.get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create the application, allowing isolated settings in tests."""

    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level, resolved_settings.app_env)

    runtime_registry = RuntimeRegistry()
    runtime_registry.register(
        create_ollama_adapter(resolved_settings.local_ollama_base_url)
    )

    runtime_process_manager = RuntimeProcessManager(
        executable_path=resolved_settings.ollama_executable_path,
        models_path=resolved_settings.ollama_models_path,
        base_url=resolved_settings.local_ollama_base_url,
        startup_timeout_seconds=resolved_settings.ollama_startup_timeout_seconds,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        engine = None

        try:
            logger.info(
                "application_starting",
                service=resolved_settings.app_name,
                version=resolved_settings.app_version,
                environment=resolved_settings.app_env,
                runtimes=runtime_registry.list_runtime_ids(),
            )

            if resolved_settings.database_enabled:
                engine = create_database_engine(
                    resolved_settings,
                    account="app",
                )
                application.state.db_engine = engine
                application.state.db_session_factory = create_session_factory(engine)

                await verify_database_connection(engine)

                logger.info(
                    "database_connected",
                    host=resolved_settings.db_host,
                    port=resolved_settings.db_port,
                    database=resolved_settings.db_name,
                )

            yield

        finally:
            try:
                await runtime_process_manager.stop()
            finally:
                try:
                    if engine is not None:
                        await engine.dispose()
                finally:
                    application.state.db_engine = None
                    application.state.db_session_factory = None

                    logger.info(
                        "application_stopping",
                        service=resolved_settings.app_name,
                    )

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description="Global, local-first AI platform API with quality-first resource management.",
        lifespan=lifespan,
    )

    application.state.settings = resolved_settings
    application.state.runtime_registry = runtime_registry
    application.state.runtime_process_manager = runtime_process_manager
    application.state.db_engine = None
    application.state.db_session_factory = None

    @application.get("/", tags=["system"], summary="Service information")
    async def root() -> dict[str, str]:
        return {
            "name": resolved_settings.app_name,
            "version": resolved_settings.app_version,
            "environment": resolved_settings.app_env,
            "docs": "/docs",
            "health": "/health",
        }

    application.include_router(health_router)
    application.include_router(versioned_router)
    application.include_router(system_router)
    application.include_router(assistant_router)
    application.include_router(models_router)
    application.include_router(installed_models_router)

    # Register specific Ollama routes before generic runtime routes.
    application.include_router(ollama_runtime_router)
    application.include_router(runtimes_router)

    return application


app = create_app()