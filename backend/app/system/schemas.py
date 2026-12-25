"""API schemas for advisory local resource assessment."""

from typing import Literal

from pydantic import BaseModel, Field

type ResourceAssessmentStatus = Literal[
    "likely_fit",
    "system_memory_constraint",
    "gpu_memory_constraint",
    "insufficient_resources",
    "gpu_memory_unknown",
]


class ResourceAssessmentRequest(BaseModel):
    """Caller-provided model requirements, ideally sourced from model metadata."""

    model_id: str = Field(min_length=1, max_length=200)
    required_ram_mb: int = Field(gt=0)
    required_vram_mb: int | None = Field(default=None, gt=0)
    ram_reserve_mb: int = Field(default=1024, ge=0)
    vram_reserve_mb: int = Field(default=512, ge=0)


class ResourceAssessmentResponse(BaseModel):
    """An estimate, not a guarantee that a model will execute successfully."""

    model_id: str
    status: ResourceAssessmentStatus
    ram_available_for_model_mb: int
    ram_requirement_mb: int
    ram_sufficient: bool
    best_gpu_name: str | None = None
    gpu_available_for_model_mb: int | None = None
    gpu_requirement_mb: int | None = None
    gpu_sufficient: bool | None = None
    quality_preserved: bool = True
    advisory_only: bool = True
    notes: list[str] = Field(default_factory=list)
