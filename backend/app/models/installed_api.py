
"""Unified API for managing models installed across AI runtimes."""

import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from backend.app.models.installed_schemas import (
    DeleteInstalledModelResponse,
    InstalledModel,
    InstalledModelDetailResponse,
    InstalledModelListResponse,
    PullInstalledModelRequest,
)
from backend.app.runtimes.errors import (
    RuntimeExecutionError,
    RuntimeUnavailableError,
)
from backend.app.runtimes.registry import (
    RuntimeCapabilityError,
    RuntimeNotFoundError,
    RuntimeRegistry,
)

router = APIRouter(
    prefix="/api/v1/installed-models",
    tags=["installed-models"],
)


def encode_progress(event: dict[str, Any]) -> str:
    """Encode one download progress event as NDJSON."""

    return json.dumps(event, separators=(",", ":")) + "\n"


@router.get(
    "",
    response_model=InstalledModelListResponse,
    summary="List models installed across AI runtimes",
)
async def list_installed_models(
    request: Request,
) -> InstalledModelListResponse:
    """Return a unified inventory of installed models."""

    registry: RuntimeRegistry = request.app.state.runtime_registry

    installed_models: list[InstalledModel] = []

    for runtime_id in registry.list_runtime_ids():
        runtime = registry.get(runtime_id)

        if "model_management" not in runtime.capabilities:
            continue

        model_runtime = registry.get_model_management_runtime(runtime_id)

        try:
            models = await model_runtime.list_models()
        except RuntimeUnavailableError:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Runtime '{runtime_id}' is unavailable. "
                    "The installed-model inventory could not be completed."
                ),
            ) from None
        except RuntimeExecutionError:
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Runtime '{runtime_id}' failed to return its "
                    "installed models."
                ),
            ) from None

        installed_models.extend(
            InstalledModel(**model)
            for model in models
        )

    return InstalledModelListResponse(
        total=len(installed_models),
        items=installed_models,
    )


@router.get(
    "/{runtime_id}/{model_name:path}",
    response_model=InstalledModelDetailResponse,
    summary="Inspect an installed model",
)
async def inspect_installed_model(
    runtime_id: str,
    model_name: str,
    request: Request,
) -> InstalledModelDetailResponse:
    """Retrieve detailed information about an installed model."""

    registry: RuntimeRegistry = request.app.state.runtime_registry

    try:
        runtime = registry.get_model_management_runtime(runtime_id)
    except RuntimeNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"Runtime '{runtime_id}' is not registered.",
        ) from None
    except RuntimeCapabilityError:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Runtime '{runtime_id}' does not support model management."
            ),
        ) from None

    try:
        details = await runtime.show_model(model_name)
    except RuntimeUnavailableError:
        raise HTTPException(
            status_code=503,
            detail=f"Runtime '{runtime_id}' is unavailable.",
        ) from None
    except RuntimeExecutionError:
        raise HTTPException(
            status_code=502,
            detail=(
                f"Runtime '{runtime_id}' failed to inspect "
                f"model '{model_name}'."
            ),
        ) from None

    return InstalledModelDetailResponse(
        runtime_id=runtime_id,
        model_name=model_name,
        details=details,
    )


@router.post(
    "/pull",
    summary="Download a model through an AI runtime",
)
async def pull_installed_model(
    payload: PullInstalledModelRequest,
    request: Request,
) -> StreamingResponse:
    """Download a model and stream progress as NDJSON."""

    registry: RuntimeRegistry = request.app.state.runtime_registry

    try:
        runtime = registry.get_model_management_runtime(
            payload.runtime_id
        )
    except RuntimeNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Runtime '{payload.runtime_id}' is not registered."
            ),
        ) from None
    except RuntimeCapabilityError:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Runtime '{payload.runtime_id}' "
                "does not support model management."
            ),
        ) from None

    async def progress_events() -> AsyncIterator[str]:
        """Yield download progress and structured error events."""

        try:
            async for event in runtime.pull_model(payload.model_name):
                yield encode_progress(event)

        except RuntimeUnavailableError:
            yield encode_progress(
                {
                    "event": "error",
                    "runtime_id": payload.runtime_id,
                    "model_name": payload.model_name,
                    "error": (
                        f"Runtime '{payload.runtime_id}' "
                        "became unavailable during download."
                    ),
                    "done": True,
                }
            )

        except RuntimeExecutionError:
            yield encode_progress(
                {
                    "event": "error",
                    "runtime_id": payload.runtime_id,
                    "model_name": payload.model_name,
                    "error": (
                        f"Runtime '{payload.runtime_id}' "
                        "failed to download the requested model."
                    ),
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
    "/{runtime_id}/{model_name:path}",
    response_model=DeleteInstalledModelResponse,
    summary="Delete a model through an AI runtime",
)
async def delete_installed_model(
    runtime_id: str,
    model_name: str,
    request: Request,
) -> DeleteInstalledModelResponse:
    """Delete an installed model through its registered runtime."""

    registry: RuntimeRegistry = request.app.state.runtime_registry

    try:
        runtime = registry.get_model_management_runtime(runtime_id)
    except RuntimeNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"Runtime '{runtime_id}' is not registered.",
        ) from None
    except RuntimeCapabilityError:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Runtime '{runtime_id}' does not support model management."
            ),
        ) from None

    try:
        await runtime.delete_model(model_name)
    except RuntimeUnavailableError:
        raise HTTPException(
            status_code=503,
            detail=f"Runtime '{runtime_id}' is unavailable.",
        ) from None
    except RuntimeExecutionError:
        raise HTTPException(
            status_code=502,
            detail=(
                f"Runtime '{runtime_id}' failed to delete "
                f"model '{model_name}'."
            ),
        ) from None

    return DeleteInstalledModelResponse(
        runtime_id=runtime_id,
        model_name=model_name,
        deleted=True,
    )
