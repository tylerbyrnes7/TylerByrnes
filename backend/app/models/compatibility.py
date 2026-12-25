"""Conservative local language-model compatibility estimation."""

from typing import Literal

from backend.app.models.schemas import (
    ExecutionMemoryEstimate,
    ExecutionMethod,
    ModelCompatibilityResult,
    ModelMetadata,
    ModelResourceEstimate,
)
from backend.app.system.hardware import HardwareReport

MB = 1024**2


type CompatibilityStatus = Literal[
    "recommended",
    "compatible",
    "limited",
    "incompatible",
    "unknown",
]


def _required_execution_estimate(
    estimate: ModelResourceEstimate,
    method: ExecutionMethod,
) -> ExecutionMemoryEstimate:
    """Return an execution estimate or report missing estimator output."""

    if method == "cpu":
        result = estimate.cpu_execution
    elif method == "gpu":
        result = estimate.gpu_execution
    else:
        result = estimate.hybrid_execution

    if result is None:
        raise ValueError(f"The resource estimate is missing {method} execution data.")

    return result


def _kv_cache_bytes(
    model: ModelMetadata,
    batch_size: int = 1,
) -> int | None:
    """Estimate KV-cache memory for the configured batch size."""

    layer_count = model.layer_count
    kv_head_count = model.kv_head_count
    head_dimension = model.head_dimension

    if (
        layer_count is None
        or kv_head_count is None
        or head_dimension is None
    ):
        return None

    return (
        2
        * layer_count
        * kv_head_count
        * head_dimension
        * model.context_length
        * batch_size
        * model.kv_cache_bytes_per_element
    )


def _round_up_mb(size_bytes: int) -> int:
    """Convert bytes to MiB, rounding upward."""

    return (size_bytes + MB - 1) // MB


def _proportional_allocation(
    total_mb: int,
    allocated_layers: int,
    total_layers: int,
) -> tuple[int, int]:
    """Estimate CPU and GPU memory shares using layer proportions."""

    gpu_mb = (
        total_mb * allocated_layers + total_layers - 1
    ) // total_layers

    cpu_mb = total_mb - gpu_mb

    return cpu_mb, gpu_mb


def estimate_model_resources(
    model: ModelMetadata,
    gpu_offload_layers: int | None = None,
    batch_size: int = 1,
    gpu_runtime_overhead_mb: int = 0,
) -> ModelResourceEstimate:
    """Estimate CPU, GPU and hybrid memory requirements.

    Weight memory is based on the exact model file size supplied in
    ModelMetadata. KV-cache memory scales with context length and batch size.

    Hybrid weight and KV-cache allocation uses layer proportions. This is
    approximate because model tensors are not evenly distributed by layer.

    GPU-specific runtime overhead is added to VRAM requirements only.
    """

    if batch_size < 1:
        raise ValueError("Batch size must be at least one.")

    if gpu_runtime_overhead_mb < 0:
        raise ValueError("GPU runtime overhead cannot be negative.")

    if model.model_size_bytes is None:
        raise ValueError(
            "Model file size is required for a weight-memory estimate."
        )

    kv_cache_bytes = _kv_cache_bytes(model, batch_size)

    if kv_cache_bytes is None:
        raise ValueError(
            "Complete architecture metadata is required for KV-cache estimation."
        )

    total_layers = model.layer_count

    if total_layers is None:
        raise ValueError("Layer count is required for hybrid estimation.")

    if gpu_offload_layers is None:
        gpu_offload_layers = max(1, total_layers // 2)

    if not 0 <= gpu_offload_layers <= total_layers:
        raise ValueError(
            "GPU offload layers must be between zero and the total layer count."
        )

    weight_memory_mb = _round_up_mb(model.model_size_bytes)
    kv_cache_mb = _round_up_mb(kv_cache_bytes)
    runtime_overhead_mb = model.runtime_overhead_mb

    cpu_execution = ExecutionMemoryEstimate(
        estimated_ram_mb=(
            weight_memory_mb
            + kv_cache_mb
            + runtime_overhead_mb
        ),
        estimated_vram_mb=0,
    )

    gpu_execution = ExecutionMemoryEstimate(
        estimated_ram_mb=runtime_overhead_mb,
        estimated_vram_mb=(
            weight_memory_mb
            + kv_cache_mb
            + runtime_overhead_mb
            + gpu_runtime_overhead_mb
        ),
    )

    cpu_weights_mb, gpu_weights_mb = _proportional_allocation(
        weight_memory_mb,
        gpu_offload_layers,
        total_layers,
    )

    cpu_kv_mb, gpu_kv_mb = _proportional_allocation(
        kv_cache_mb,
        gpu_offload_layers,
        total_layers,
    )

    hybrid_execution = ExecutionMemoryEstimate(
        estimated_ram_mb=(
            cpu_weights_mb
            + cpu_kv_mb
            + runtime_overhead_mb
        ),
        estimated_vram_mb=(
            gpu_weights_mb
            + gpu_kv_mb
            + runtime_overhead_mb
            + gpu_runtime_overhead_mb
        ),
    )

    return ModelResourceEstimate(
        model_id=model.model_id,
        estimated_weight_memory_mb=weight_memory_mb,
        estimated_kv_cache_mb=kv_cache_mb,
        estimated_runtime_overhead_mb=runtime_overhead_mb,
        estimated_gpu_runtime_overhead_mb=gpu_runtime_overhead_mb,
        estimated_total_ram_mb=hybrid_execution.estimated_ram_mb,
        estimated_total_vram_mb=hybrid_execution.estimated_vram_mb,
        context_length=model.context_length,
        batch_size=batch_size,
        cpu_execution=cpu_execution,
        gpu_execution=gpu_execution,
        hybrid_execution=hybrid_execution,
        hybrid_gpu_offload_layers=gpu_offload_layers,
        hybrid_total_layers=total_layers,
        estimate_confidence="approximate",
    )


def assess_model_compatibility(
    model: ModelMetadata,
    hardware: HardwareReport,
    execution_method: ExecutionMethod,
    *,
    batch_size: int = 1,
    ram_reserve_mb: int = 0,
    vram_reserve_mb: int = 0,
    gpu_runtime_overhead_mb: int = 0,
) -> ModelCompatibilityResult:
    """Assess compatibility and automatically select hybrid GPU layers."""

    if execution_method not in model.supported_execution_methods:
        return ModelCompatibilityResult(
            model_id=model.model_id,
            status="incompatible",
            execution_method=execution_method,
            reasons=[
                "This execution method is not supported by the model profile."
            ],
        )

    if batch_size < 1:
        raise ValueError("Batch size must be at least one.")

    if ram_reserve_mb < 0 or vram_reserve_mb < 0:
        raise ValueError("Memory reserves cannot be negative.")

    if gpu_runtime_overhead_mb < 0:
        raise ValueError("GPU runtime overhead cannot be negative.")

    try:
        estimate = estimate_model_resources(
            model,
            batch_size=batch_size,
            gpu_runtime_overhead_mb=gpu_runtime_overhead_mb,
        )
    except ValueError as error:
        return ModelCompatibilityResult(
            model_id=model.model_id,
            status="unknown",
            execution_method=execution_method,
            reasons=[str(error)],
            warnings=[
                "The model cannot be assessed reliably until its metadata is verified."
            ],
        )

    known_gpu_memory = [
        memory
        for gpu in hardware.gpus
        if (memory := gpu.free_memory_mb) is not None
    ]
    best_gpu_memory = max(known_gpu_memory, default=None)

    available_ram = max(
        0,
        hardware.available_ram_mb - ram_reserve_mb,
    )

    available_vram = (
        max(0, best_gpu_memory - vram_reserve_mb)
        if best_gpu_memory is not None
        else None
    )

    reasons: list[str] = []
    warnings: list[str] = []

    ram_sufficient: bool
    vram_sufficient: bool | None = None
    status: CompatibilityStatus

    if execution_method == "cpu":
        required = _required_execution_estimate(estimate, "cpu")
        ram_sufficient = (
            available_ram >= required.estimated_ram_mb
        )

        if ram_sufficient:
            status = "compatible"
            reasons.append(
                "Estimated CPU memory requirements fit the usable system RAM."
            )
        else:
            status = "incompatible"
            reasons.append(
                "Insufficient usable system RAM for CPU execution."
            )

    elif execution_method == "gpu":
        required = _required_execution_estimate(estimate, "gpu")

        ram_sufficient = (
            available_ram >= required.estimated_ram_mb
        )

        if best_gpu_memory is None:
            if not ram_sufficient:
                status = "incompatible"
                reasons.append(
                    "Insufficient usable system RAM for GPU execution."
                )
            else:
                status = "unknown"
                reasons.append(
                    "GPU memory could not be measured."
                )
        else:
            assert available_vram is not None
            vram_sufficient = (
                available_vram >= required.estimated_vram_mb
            )

            if not ram_sufficient:
                status = "incompatible"
                reasons.append(
                    "Insufficient usable system RAM for GPU execution."
                )
            elif not vram_sufficient:
                status = "incompatible"
                reasons.append(
                    "Insufficient usable GPU memory for full-GPU execution."
                )
            else:
                status = "recommended"
                reasons.append(
                    "Estimated memory requirements fit usable system RAM "
                    "and GPU VRAM."
                )

    else:
        total_layers = model.layer_count

        if total_layers is None or total_layers < 2:
            return ModelCompatibilityResult(
                model_id=model.model_id,
                status="unknown",
                execution_method=execution_method,
                estimated_resources=estimate,
                reasons=[
                    (
                        "At least two model layers are required to estimate "
                        "a hybrid CPU/GPU allocation."
                    )
                ],
            )

        if best_gpu_memory is None:
            minimum_ram_estimate = estimate_model_resources(
                model,
                gpu_offload_layers=total_layers - 1,
                batch_size=batch_size,
                gpu_runtime_overhead_mb=gpu_runtime_overhead_mb,
            )

            minimum_ram_required = _required_execution_estimate(
                minimum_ram_estimate,
                "hybrid",
            )
            if available_ram < minimum_ram_required.estimated_ram_mb:
                return ModelCompatibilityResult(
                    model_id=model.model_id,
                    status="incompatible",
                    execution_method=execution_method,
                    ram_sufficient=False,
                    vram_sufficient=None,
                    estimated_resources=minimum_ram_estimate,
                    reasons=[
                        (
                            "Available usable system RAM is insufficient "
                            "for every valid hybrid allocation."
                        )
                    ],
                    warnings=[
                        (
                            "GPU memory could not be measured, so VRAM "
                            "compatibility remains unknown."
                        )
                    ],
                )

            return ModelCompatibilityResult(
                model_id=model.model_id,
                status="unknown",
                execution_method=execution_method,
                estimated_resources=estimate,
                reasons=[
                    "GPU memory could not be measured for hybrid execution."
                ],
            )

        assert available_vram is not None

        # RAM requirements decrease as more layers move to the GPU.
        # VRAM requirements increase as more layers move to the GPU.
        #
        # If RAM does not fit, search toward more GPU layers.
        # If VRAM does not fit, search toward fewer GPU layers.

        candidates: dict[int, ModelResourceEstimate] = {}
        low = 1
        high = total_layers - 1
        selected_estimate: ModelResourceEstimate | None = None

        while low <= high:
            gpu_layers = (low + high) // 2

            candidate = estimate_model_resources(
                model,
                gpu_offload_layers=gpu_layers,
                batch_size=batch_size,
                gpu_runtime_overhead_mb=gpu_runtime_overhead_mb,
            )

            candidates[gpu_layers] = candidate
            required = _required_execution_estimate(candidate, "hybrid")

            ram_fits = (
                available_ram >= required.estimated_ram_mb
            )
            vram_fits = (
                available_vram >= required.estimated_vram_mb
            )

            if ram_fits and vram_fits:
                selected_estimate = candidate
                low = gpu_layers + 1

            elif not ram_fits:
                low = gpu_layers + 1

            else:
                high = gpu_layers - 1

        if selected_estimate is not None:
            estimate = selected_estimate
            ram_sufficient = True
            vram_sufficient = True
            status = "compatible"

            reasons.append(
                "Automatically selected "
                f"{estimate.hybrid_gpu_offload_layers} of {total_layers} "
                "layers for GPU execution."
            )
            reasons.append(
                "Estimated hybrid memory requirements fit usable "
                "system RAM and GPU VRAM."
            )

        else:
            if 1 not in candidates:
                candidates[1] = estimate_model_resources(
                    model,
                    gpu_offload_layers=1,
                    batch_size=batch_size,
                    gpu_runtime_overhead_mb=gpu_runtime_overhead_mb,
                )

            if total_layers - 1 not in candidates:
                candidates[total_layers - 1] = estimate_model_resources(
                    model,
                    gpu_offload_layers=total_layers - 1,
                    batch_size=batch_size,
                    gpu_runtime_overhead_mb=gpu_runtime_overhead_mb,
                )

            minimum_gpu_estimate = candidates[1]
            maximum_gpu_estimate = candidates[total_layers - 1]

            maximum_required = _required_execution_estimate(
                maximum_gpu_estimate,
                "hybrid",
            )
            minimum_required = _required_execution_estimate(
                minimum_gpu_estimate,
                "hybrid",
            )

            ram_sufficient = (
                available_ram >= maximum_required.estimated_ram_mb
            )

            vram_sufficient = (
                available_vram >= minimum_required.estimated_vram_mb
            )

            endpoint_estimates = [
                minimum_gpu_estimate,
                maximum_gpu_estimate,
            ]

            estimate = min(
                endpoint_estimates,
                key=lambda candidate: (
                    max(
                        0,
                        _required_execution_estimate(
                            candidate,
                            "hybrid",
                        ).estimated_ram_mb
                        - available_ram,
                    )
                    + max(
                        0,
                        _required_execution_estimate(
                            candidate,
                            "hybrid",
                        ).estimated_vram_mb
                        - available_vram,
                    )
                ),
            )

            status = "incompatible"

            if not ram_sufficient:
                reasons.append(
                    "Available usable system RAM is insufficient for "
                    "every valid hybrid allocation."
                )

            if not vram_sufficient:
                reasons.append(
                    "Available usable GPU memory is insufficient for "
                    "every valid hybrid allocation."
                )

            if ram_sufficient and vram_sufficient:
                reasons.append(
                    "No single hybrid allocation fits both memory limits, "
                    "although each resource can fit at a different allocation."
                )
            else:
                reasons.append(
                    "No tested hybrid allocation fits both memory limits."
                )

    warnings.append(
        "This is an advisory estimate, not a guarantee of successful execution."
    )

    warnings.append(
        "Hybrid layer allocation is proportional and approximate. Actual "
        "memory use depends on architecture, tensor placement, runtime "
        "and loading configuration."
    )

    warnings.append(
        "The estimate assumes the supplied model file size represents "
        "the exact file loaded by the inference runtime."
    )

    if model.metadata_status != "verified":
        warnings.append(
            "Some model metadata has not been fully verified."
        )

    return ModelCompatibilityResult(
        model_id=model.model_id,
        status=status,
        execution_method=execution_method,
        ram_sufficient=ram_sufficient,
        vram_sufficient=vram_sufficient,
        estimated_resources=estimate,
        reasons=reasons,
        warnings=warnings,
    )