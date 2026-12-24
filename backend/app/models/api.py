"""Model catalogue, discovery and compatibility endpoints."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from backend.app.config.settings import get_settings
from backend.app.models.catalog import (
    get_model_by_id,
    list_models,
    search_models,
)
from backend.app.models.compatibility import assess_model_compatibility
from backend.app.models.schemas import (
    ModelCatalogResponse,
    ModelCompatibilityRequest,
    ModelCompatibilityResult,
    ModelFormat,
    ModelMetadata,
    ModelTask,
)
from backend.app.models.services.huggingface import (
    get_huggingface_model_details,
    search_huggingface_models,
)
from backend.app.models.services.normalization import (
    normalize_huggingface_model,
)
from backend.app.system.hardware import detect_hardware

router = APIRouter(prefix="/api/v1/models", tags=["models"])


@router.get("", response_model=ModelCatalogResponse)
def models_list(
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> ModelCatalogResponse:
    """List catalogue models using simple offset pagination."""

    models = list_models()

    return ModelCatalogResponse(
        total=len(models),
        offset=offset,
        limit=limit,
        items=models[offset : offset + limit],
    )


@router.get("/search", response_model=ModelCatalogResponse)
def models_search(
    q: str | None = None,
    task: ModelTask | None = None,
    format: ModelFormat | None = None,
    family: str | None = None,
    max_parameters: Annotated[float | None, Query(gt=0)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> ModelCatalogResponse:
    """Search and filter models by text, task, format, family and size."""

    results = search_models(
        query=q,
        task=task,
        model_format=format,
        family=family,
        max_parameters=max_parameters,
    )

    return ModelCatalogResponse(
        total=len(results),
        offset=offset,
        limit=limit,
        items=results[offset : offset + limit],
    )


@router.get("/discover")
def discover_huggingface_models(
    q: Annotated[str, Query(min_length=1, max_length=200)],
    limit: Annotated[int, Query(ge=1, le=100)] = 10,
) -> dict:
    """Search public models on Hugging Face."""

    try:
        results = search_huggingface_models(query=q, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="Hugging Face model discovery is temporarily unavailable.",
        ) from exc

    return {
        "query": q,
        "total": len(results),
        "items": results,
    }


@router.get("/discover/normalized/{repo_id:path}")
def discover_normalized_huggingface_model(repo_id: str) -> dict:
    """Retrieve and normalize metadata for a Hugging Face repository."""

    try:
        details = get_huggingface_model_details(repo_id)
        return normalize_huggingface_model(details)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="Unable to retrieve or normalize Hugging Face repository metadata.",
        ) from exc


@router.get("/discover/{repo_id:path}")
def discover_huggingface_model_details(repo_id: str) -> dict:
    """Retrieve metadata for one public Hugging Face repository."""

    try:
        return get_huggingface_model_details(repo_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="Hugging Face model discovery is temporarily unavailable.",
        ) from exc


@router.post(
    "/{model_id}/compatibility",
    response_model=ModelCompatibilityResult,
)
def model_compatibility(
    model_id: str,
    request: ModelCompatibilityRequest,
) -> ModelCompatibilityResult:
    """Assess whether a catalogue model fits the current machine."""

    model = get_model_by_id(model_id)

    if model is None:
        raise HTTPException(
            status_code=404,
            detail="Model not found in the local catalogue.",
        )

    if request.context_length is not None:
        if request.context_length > model.context_length:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Requested context length exceeds the model profile's "
                    "configured context length."
                ),
            )

        model = model.model_copy(
            update={"context_length": request.context_length}
        )

    settings = get_settings()
    hardware = detect_hardware()

    # Use the configured reserve when the request does not specify one.
    vram_reserve_mb = (
        request.vram_reserve_mb
        if request.vram_reserve_mb is not None
        else settings.gpu_vram_reserve_mb
    )

    return assess_model_compatibility(
        model,
        hardware,
        request.execution_method,
        batch_size=request.batch_size,
        ram_reserve_mb=request.ram_reserve_mb,
        vram_reserve_mb=vram_reserve_mb,
        gpu_runtime_overhead_mb=settings.gpu_runtime_overhead_mb,
    )


@router.get("/{model_id}", response_model=ModelMetadata)
def model_detail(model_id: str) -> ModelMetadata:
    """Return one model profile by its catalogue ID."""

    model = get_model_by_id(model_id)

    if model is None:
        raise HTTPException(status_code=404, detail="Model not found.")

    return model