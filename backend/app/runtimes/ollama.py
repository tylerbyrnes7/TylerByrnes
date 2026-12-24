"""API endpoints for managing the local Ollama runtime."""

import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.app.runtimes.installation import detect_executable
from backend.app.runtimes.process_manager import (
    RuntimeProcessError,
    RuntimeProcessManager,
)
from backend.app.services.ollama import (
    OllamaClient,
    OllamaResponseError,
    OllamaUnavailableError,
)

router = APIRouter(
    prefix="/api/v1/runtimes/ollama",
    tags=["runtimes", "ollama"],
)


class PullModelRequest(BaseModel):
    """Request to download a model into Ollama."""

    model: str = Field(min_length=1, max_length=200)


def get_ollama_client(request: Request) -> OllamaClient:
    """Create an Ollama client using application settings."""

    settings = request.app.state.settings

    return OllamaClient(settings.local_ollama_base_url)


def get_process_manager(request: Request) -> RuntimeProcessManager:
    """Retrieve the application-managed runtime process manager."""

    manager = getattr(request.app.state, "runtime_process_manager", None)

    if manager is None:
        raise HTTPException(
            status_code=503,
            detail="Runtime process management is not configured.",
        )

    return manager


def raise_runtime_error(error: Exception) -> None:
    """Translate Ollama service errors into HTTP errors."""

    if isinstance(error, OllamaUnavailableError):
        raise HTTPException(
            status_code=503,
            detail="The local Ollama runtime is unavailable.",
        ) from error

    if isinstance(error, OllamaResponseError):
        raise HTTPException(
            status_code=502,
            detail="The local Ollama runtime returned an invalid response.",
        ) from error


def encode_progress(event: dict[str, Any]) -> str:
    """Encode one download progress event as NDJSON."""

    return json.dumps(event, separators=(",", ":")) + "\n"


@router.get("/status")
async def get_runtime_status(request: Request) -> dict[str, Any]:
    """Check runtime availability and application process ownership."""

    client = get_ollama_client(request)

    try:
        result = await client.get_version()
    except (OllamaUnavailableError, OllamaResponseError) as error:
        raise_runtime_error(error)

    manager = getattr(request.app.state, "runtime_process_manager", None)

    managed_by_application = False
    process_id = None

    if manager is not None:
        manager_status = await manager.status()
        managed_by_application = manager_status["managed_by_application"]
        process_id = manager_status["process_id"]

    return {
        "runtime": "ollama",
        "available": True,
        "version": result.get("version"),
        "managed_by_application": managed_by_application,
        "process_id": process_id,
    }


@router.post("/start")
async def start_runtime(request: Request) -> dict[str, Any]:
    """Start Ollama if it is not already available."""

    manager = get_process_manager(request)

    try:
        result = await manager.start()
    except RuntimeProcessError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from error

    return {
        "runtime": "ollama",
        **result,
    }


@router.post("/stop")
async def stop_runtime(request: Request) -> dict[str, Any]:
    """Stop Ollama only when this application owns its process."""

    manager = get_process_manager(request)
    result = await manager.stop()

    return {
        "runtime": "ollama",
        **result,
    }


@router.get("/models")
async def list_installed_models(request: Request) -> dict[str, Any]:
    """List models currently installed in Ollama."""

    client = get_ollama_client(request)

    try:
        result = await client.list_models()
    except (OllamaUnavailableError, OllamaResponseError) as error:
        raise_runtime_error(error)

    models = result["models"]

    return {
        "runtime": "ollama",
        "total": len(models),
        "models": models,
    }


@router.get("/models/{name:path}")
async def inspect_installed_model(
    name: str,
    request: Request,
) -> dict[str, Any]:
    """Retrieve detailed information about an installed model."""

    if not name.strip() or len(name) > 200:
        raise HTTPException(
            status_code=422,
            detail="Invalid model name.",
        )

    client = get_ollama_client(request)

    try:
        result = await client.show_model(name)
    except (OllamaUnavailableError, OllamaResponseError) as error:
        raise_runtime_error(error)

    return {
        "runtime": "ollama",
        "model": name,
        "details": result,
    }


@router.post("/models/pull")
async def pull_model(
    payload: PullModelRequest,
    request: Request,
) -> StreamingResponse:
    """Download a model and stream progress as NDJSON."""

    client = get_ollama_client(request)

    try:
        await client.get_version()
    except (OllamaUnavailableError, OllamaResponseError) as error:
        raise_runtime_error(error)

    async def progress_events() -> AsyncIterator[str]:
        """Yield model download progress and structured errors."""

        try:
            async for event in client.pull_model(payload.model):
                yield encode_progress(event)

        except OllamaUnavailableError:
            yield encode_progress(
                {
                    "event": "error",
                    "error": "The local Ollama runtime became unavailable.",
                    "done": True,
                }
            )

        except OllamaResponseError:
            yield encode_progress(
                {
                    "event": "error",
                    "error": "The local Ollama runtime returned invalid download data.",
                    "done": True,
                }
            )

    return StreamingResponse(
        progress_events(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.delete("/models/{name:path}")
async def delete_installed_model(
    name: str,
    request: Request,
) -> dict[str, Any]:
    """Delete a model from local Ollama storage."""

    if not name.strip() or len(name) > 200:
        raise HTTPException(
            status_code=422,
            detail="Invalid model name.",
        )

    client = get_ollama_client(request)

    try:
        await client.delete_model(name)
    except (OllamaUnavailableError, OllamaResponseError) as error:
        raise_runtime_error(error)

    return {
        "runtime": "ollama",
        "model": name,
        "deleted": True,
    }


@router.get("/installation")
async def get_runtime_installation(request: Request) -> dict[str, Any]:
    """Check whether the Ollama executable is installed."""

    settings = request.app.state.settings
    executable_path = detect_executable(settings.ollama_executable_path)

    return {
        "runtime": "ollama",
        "installed": executable_path is not None,
        "executable_path": (
            str(executable_path) if executable_path is not None else None
        ),
    }
