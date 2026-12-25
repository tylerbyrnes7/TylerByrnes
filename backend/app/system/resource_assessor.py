"""Quality-preserving, conservative resource assessment."""

from backend.app.system.hardware import HardwareReport
from backend.app.system.schemas import (
    ResourceAssessmentRequest,
    ResourceAssessmentResponse,
    ResourceAssessmentStatus,
)


def assess_resources(
    request: ResourceAssessmentRequest,
    hardware: HardwareReport,
) -> ResourceAssessmentResponse:
    """Estimate fit without silently changing model, precision or quality."""

    ram_available = max(0, hardware.available_ram_mb - request.ram_reserve_mb)
    ram_sufficient = ram_available >= request.required_ram_mb
    notes = [
        "This is an estimate based on current free memory, not a runtime guarantee.",
        "The selected model and quality settings are not changed by this assessment.",
        "Actual needs vary with model architecture, context length, runtime and other apps.",
    ]

    best_gpu = max(
        (gpu for gpu in hardware.gpus if gpu.free_memory_mb is not None),
        key=lambda gpu: gpu.free_memory_mb or 0,
        default=None,
    )

    gpu_available: int | None = None
    gpu_sufficient: bool | None = None
    gpu_name: str | None = None

    if request.required_vram_mb is not None:
        if best_gpu is None:
            gpu_sufficient = None
            notes.append(
                "GPU memory could not be measured. The runtime may support CPU execution "
                "or offloading, but this endpoint does not assume that it does."
            )
        else:
            gpu_name = best_gpu.name
            gpu_available = max(0, (best_gpu.free_memory_mb or 0) - request.vram_reserve_mb)
            gpu_sufficient = gpu_available >= request.required_vram_mb

    status: ResourceAssessmentStatus

    if not ram_sufficient and gpu_sufficient is False:
        status = "insufficient_resources"
    elif not ram_sufficient:
        status = "system_memory_constraint"
    elif gpu_sufficient is False:
        status = "gpu_memory_constraint"
    elif gpu_sufficient is None and request.required_vram_mb is not None:
        status = "gpu_memory_unknown"
    else:
        status = "likely_fit"

    if status != "likely_fit":
        notes.append(
            "Do not automatically substitute a smaller or lower-quality model. "
            "Explain the constraint and let the user choose an alternative execution plan."
        )

    return ResourceAssessmentResponse(
        model_id=request.model_id,
        status=status,
        ram_available_for_model_mb=ram_available,
        ram_requirement_mb=request.required_ram_mb,
        ram_sufficient=ram_sufficient,
        best_gpu_name=gpu_name,
        gpu_available_for_model_mb=gpu_available,
        gpu_requirement_mb=request.required_vram_mb,
        gpu_sufficient=gpu_sufficient,
        notes=notes,
    )
