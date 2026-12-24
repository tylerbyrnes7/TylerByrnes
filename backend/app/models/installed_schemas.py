
"""Schemas for models installed in AI runtimes."""

from typing import Any

from pydantic import BaseModel, Field


class InstalledModel(BaseModel):
    """Describe one model installation inside a specific runtime."""

    runtime_id: str = Field(min_length=1, max_length=100)
    model_name: str = Field(min_length=1, max_length=200)

    # Runtime-specific model information.
    size_bytes: int | None = Field(default=None, ge=0)
    modified_at: str | None = None
    digest: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class InstalledModelListResponse(BaseModel):
    """List of installed models across registered runtimes."""

    total: int = Field(ge=0)
    items: list[InstalledModel]


class InstalledModelDetailResponse(BaseModel):
    """Detailed information about one installed model."""

    runtime_id: str
    model_name: str
    details: dict[str, Any] = Field(default_factory=dict)


class PullInstalledModelRequest(BaseModel):
    """Request to download a model into a selected runtime."""

    runtime_id: str = Field(min_length=1, max_length=100)
    model_name: str = Field(min_length=1, max_length=200)


class DeleteInstalledModelResponse(BaseModel):
    """Result of deleting an installed model."""

    runtime_id: str
    model_name: str
    deleted: bool
