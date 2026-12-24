"""Generic API endpoints for registered AI runtimes."""

import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.app.runtimes.base import ModelManagementRuntime
from backend.app.runtimes.errors import (
    RuntimeExecutionError,
    RuntimeUnavailableError,
)
from backend.app.runtimes.registry import (
    RuntimeCapabilityError,
    RuntimeNotFoundError,
    RuntimeRegistry,
)

router = APIRouter(prefix="/api/v1/runtimes", tags=["runtimes"])


class PullModelRequest(BaseModel):
    """Request to download a model into a runtime."""

    model: str = Field(min_length=1, max_length=200)


def get_registry(request: Request) -> RuntimeRegistry:
    """Retrieve the application runtime registry."""

    return request.app.state.runtime_registry


def get_model_runtime(
    registry: RuntimeRegistry,
    runtime_id: str,
) -> ModelManagementRuntime:
    """Retrieve a runtime supporting model management."""

    try:
        return registry.get_model_management_runtime(runtime_id)
    except RuntimeNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"Runtime '{runtime_id.strip().lower()}' is not registered.",
        ) from None
    except RuntimeCapabilityError:
        raise HTTPException(
            status_code=501,
            detail=(
                f"Runtime '{runtime_id.strip().lower()}' "
                "does not support model management."
            ),
        ) from None


def raise_runtime_error(error: Exception) -> None:
    """Translate runtime adapter errors into HTTP errors."""

    if isinstance(error, RuntimeUnavailableError):
        raise HTTPException(
            status_code=503,
            detail="The requested AI runtime is unavailable.",
        ) from error

    if isinstance(error, RuntimeExecutionError):
        raise HTTPException(
            status_code=502,
            detail="The requested AI runtime failed to execute the operation.",
        ) from error


def encode_progress(event: dict[str, Any]) -> str:
    """Encode one download progress event as NDJSON."""

    return json.dumps(event, separators=(",", ":")) + "\n"


@router.get("", summary="List registered AI runtimes")
async def list_runtimes(request: Request) -> dict[str, object]:
    """Return registered runtimes and their supported capabilities."""

    registry = get_registry(request)

    items = [
        {
            "runtime_id": runtime_id,
            "capabilities": sorted(registry.get(runtime_id).capabilities),
        }
        for runtime_id in registry.list_runtime_ids()
    ]

    return {
        "total": len(items),
        "items": items,
    }


@router.get("/{runtime_id}/health", summary="Check runtime health")
async def get_runtime_health(
    runtime_id: str,
    request: Request,
) -> dict[str, Any]:
    """Check whether a registered runtime is available."""

    registry = get_registry(request)

    try:
        runtime = registry.get(runtime_id)
    except RuntimeNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"Runtime '{runtime_id}' is not registered.",
        ) from None

    try:
        result = await runtime.health()
    except RuntimeUnavailableError:
        return {
            "runtime_id": runtime.runtime_id,
            "available": False,
            "version": None,
        }

    return {
        "runtime_id": runtime.runtime_id,
        "available": bool(result.get("available", False)),
        "version": result.get("version"),
    }


@router.get(
    "/{runtime_id}/models",
    summary="List models installed in a runtime",
)
async def list_runtime_models(
    runtime_id: str,
    request: Request,
) -> dict[str, Any]:
    """List models installed in the selected runtime."""

    runtime = get_model_runtime(get_registry(request), runtime_id)

    try:
        models = await runtime.list_models()
    except (RuntimeUnavailableError, RuntimeExecutionError) as error:
        raise_runtime_error(error)

    return {
        "runtime": runtime.runtime_id,
        "total": len(models),
        "models": models,
    }


@router.get(
    "/{runtime_id}/models/{model:path}",
    summary="Inspect a model installed in a runtime",
)
async def inspect_runtime_model(
    runtime_id: str,
    model: str,
    request: Request,
) -> dict[str, Any]:
    """Retrieve detailed information about an installed model."""

    if not model.strip() or len(model) > 200:
        raise HTTPException(
            status_code=422,
            detail="Invalid model name.",
        )

    runtime = get_model_runtime(get_registry(request), runtime_id)

    try:
        details = await runtime.show_model(model)
    except (RuntimeUnavailableError, RuntimeExecutionError) as error:
        raise_runtime_error(error)

    return {
        "runtime": runtime.runtime_id,
        "model": model,
        "details": details,
    }


@router.post(
    "/{runtime_id}/models/pull",
    summary="Download a model into a runtime",
)
async def pull_runtime_model(
    runtime_id: str,
    payload: PullModelRequest,
    request: Request,
) -> StreamingResponse:
    """Download a model and stream progress as NDJSON."""

    runtime = get_model_runtime(get_registry(request), runtime_id)

    async def progress_events() -> AsyncIterator[str]:
        """Yield model download progress and structured errors."""

        try:
            async for event in runtime.pull_model(payload.model):
                yield encode_progress(event)

        except RuntimeUnavailableError:
            yield encode_progress(
                {
                    "event": "error",
                    "error": "The requested AI runtime became unavailable.",
                    "done": True,
                }
            )

        except RuntimeExecutionError:
            yield encode_progress(
                {
                    "event": "error",
                    "error": "The requested AI runtime failed to download the model.",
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


@router.delete(
    "/{runtime_id}/models/{model:path}",
    summary="Delete a model from a runtime",
)
async def delete_runtime_model(
    runtime_id: str,
    model: str,
    request: Request,
) -> dict[str, Any]:
    """Delete a model from the selected runtime."""

    if not model.strip() or len(model) > 200:
        raise HTTPException(
            status_code=422,
            detail="Invalid model name.",
        )

    runtime = get_model_runtime(get_registry(request), runtime_id)

    try:
        await runtime.delete_model(model)
    except (RuntimeUnavailableError, RuntimeExecutionError) as error:
        raise_runtime_error(error)

    return {
        "runtime": runtime.runtime_id,
        "model": model,
        "deleted": True,
    }
