
"""Tests for local model compatibility estimation."""

import pytest

from backend.app.models.compatibility import (
    assess_model_compatibility,
    estimate_model_resources,
)
from backend.app.models.schemas import ModelMetadata, ModelResourceEstimate
from backend.app.system.hardware import GPUInfo, HardwareReport


def _model(**overrides: object) -> ModelMetadata:
    values: dict[str, object] = {
        "model_id": "test-model",
        "name": "Test Model",
        "family": "Test",
        "parameter_count_billions": 3.0,
        "model_format": "gguf",
        "quantization": "Q4_K_M",
        "model_size_bytes": 2 * 1024**3,
        "context_length": 4096,
        "layer_count": 28,
        "kv_head_count": 8,
        "head_dimension": 128,
        "runtime_overhead_mb": 512,
        "supported_tasks": ["chat"],
        "supported_execution_methods": ["cpu", "gpu", "hybrid"],
    }
    values.update(overrides)
    return ModelMetadata.model_validate(values)


def _hardware(
    *,
    ram_mb: int = 8192,
    vram_mb: int | None = 8192,
) -> HardwareReport:
    gpus = []

    if vram_mb is not None:
        gpus.append(
            GPUInfo(
                name="Test GPU",
                vendor="Test",
                total_memory_mb=8192,
                free_memory_mb=vram_mb,
                detection_method="test",
            )
        )

    return HardwareReport(
        operating_system="TestOS",
        operating_system_version="1",
        architecture="x86_64",
        python_version="3.13",
        cpu_name="Test CPU",
        logical_cpu_count=8,
        physical_cpu_count=4,
        total_ram_mb=16384,
        available_ram_mb=ram_mb,
        storage_total_gb=500,
        storage_free_gb=200,
        gpus=gpus,
    )


def test_estimates_weights_and_kv_cache() -> None:
    estimate = estimate_model_resources(_model())

    assert estimate.estimated_weight_memory_mb == 2048
    assert estimate.estimated_kv_cache_mb == 448
    assert estimate.estimated_runtime_overhead_mb == 512

    # Default hybrid allocation: 14 of 28 layers on GPU.
    assert estimate.estimated_total_ram_mb == 1760
    assert estimate.estimated_total_vram_mb == 1760


def test_estimates_cpu_gpu_and_hybrid_memory_separately() -> None:
    estimate = estimate_model_resources(_model())

    assert estimate.cpu_execution is not None
    assert estimate.cpu_execution.estimated_ram_mb == 3008
    assert estimate.cpu_execution.estimated_vram_mb == 0

    assert estimate.gpu_execution is not None
    assert estimate.gpu_execution.estimated_ram_mb == 512
    assert estimate.gpu_execution.estimated_vram_mb == 3008

    assert estimate.hybrid_execution is not None
    assert estimate.hybrid_execution.estimated_ram_mb == 1760
    assert estimate.hybrid_execution.estimated_vram_mb == 1760


def test_batch_size_scales_kv_cache() -> None:
    single = estimate_model_resources(_model(), batch_size=1)
    double = estimate_model_resources(_model(), batch_size=2)

    assert single.estimated_kv_cache_mb == 448
    assert double.estimated_kv_cache_mb == 896
    assert double.batch_size == 2


def test_rejects_invalid_batch_size() -> None:
    with pytest.raises(ValueError, match="Batch size"):
        estimate_model_resources(_model(), batch_size=0)


def test_recommends_gpu_when_resources_are_sufficient() -> None:
    result = assess_model_compatibility(_model(), _hardware(), "gpu")

    assert result.status == "recommended"
    assert result.ram_sufficient is True
    assert result.vram_sufficient is True


def test_rejects_full_gpu_execution_when_vram_is_insufficient() -> None:
    result = assess_model_compatibility(
        _model(),
        _hardware(vram_mb=2048),
        "gpu",
    )

    assert result.status == "incompatible"
    assert result.vram_sufficient is False


def test_cpu_execution_uses_system_ram_estimate() -> None:
    result = assess_model_compatibility(
        _model(),
        _hardware(ram_mb=3008),
        "cpu",
    )

    assert result.status == "compatible"
    assert result.ram_sufficient is True
    assert result.vram_sufficient is None


def test_cpu_execution_rejects_insufficient_system_ram() -> None:
    result = assess_model_compatibility(
        _model(),
        _hardware(ram_mb=3007),
        "cpu",
    )

    assert result.status == "incompatible"
    assert result.ram_sufficient is False


def test_ram_reserve_is_subtracted_before_assessment() -> None:
    result = assess_model_compatibility(
        _model(),
        _hardware(ram_mb=4000),
        "cpu",
        ram_reserve_mb=1024,
    )

    # 4000 - 1024 = 2976 MiB, below the 3008 MiB requirement.
    assert result.status == "incompatible"
    assert result.ram_sufficient is False


def test_vram_reserve_is_subtracted_before_assessment() -> None:
    result = assess_model_compatibility(
        _model(),
        _hardware(vram_mb=3500),
        "gpu",
        vram_reserve_mb=512,
    )

    # 3500 - 512 = 2988 MiB, below the 3008 MiB requirement.
    assert result.status == "incompatible"
    assert result.vram_sufficient is False


def test_hybrid_execution_uses_both_memory_estimates() -> None:
    result = assess_model_compatibility(
        _model(),
        _hardware(ram_mb=1760, vram_mb=1760),
        "hybrid",
    )

    assert result.status == "compatible"
    assert result.ram_sufficient is True
    assert result.vram_sufficient is True
    assert result.estimated_resources is not None
    assert result.estimated_resources.hybrid_gpu_offload_layers == 14


def test_hybrid_execution_automatically_reduces_gpu_offload() -> None:
    result = assess_model_compatibility(
        _model(),
        _hardware(ram_mb=8192, vram_mb=1759),
        "hybrid",
    )

    assert result.status == "compatible"
    assert result.ram_sufficient is True
    assert result.vram_sufficient is True
    assert result.estimated_resources is not None
    assert result.estimated_resources.hybrid_gpu_offload_layers == 13


def test_hybrid_execution_selects_maximum_fitting_gpu_layers() -> None:
    result = assess_model_compatibility(
        _model(),
        _hardware(ram_mb=8192, vram_mb=2000),
        "hybrid",
    )

    assert result.status == "compatible"
    assert result.estimated_resources is not None
    assert result.estimated_resources.hybrid_gpu_offload_layers == 16


def test_returns_unknown_when_architecture_metadata_is_missing() -> None:
    result = assess_model_compatibility(
        _model(layer_count=None),
        _hardware(),
        "gpu",
    )

    assert result.status == "unknown"
    assert result.estimated_resources is None


def test_returns_unknown_when_model_file_size_is_missing() -> None:
    result = assess_model_compatibility(
        _model(model_size_bytes=None),
        _hardware(),
        "cpu",
    )

    assert result.status == "unknown"
    assert result.estimated_resources is None


def test_gpu_unknown_when_gpu_memory_cannot_be_measured() -> None:
    result = assess_model_compatibility(
        _model(),
        _hardware(vram_mb=None),
        "gpu",
    )

    assert result.status == "unknown"
    assert result.vram_sufficient is None


def test_rejects_unsupported_execution_method() -> None:
    result = assess_model_compatibility(
        _model(supported_execution_methods=["cpu"]),
        _hardware(),
        "gpu",
    )

    assert result.status == "incompatible"
    assert result.estimated_resources is None


def test_hybrid_estimate_with_7_gpu_layers() -> None:
    estimate = estimate_model_resources(
        _model(),
        gpu_offload_layers=7,
    )

    assert estimate.hybrid_gpu_offload_layers == 7
    assert estimate.hybrid_total_layers == 28

    assert estimate.hybrid_execution is not None
    assert estimate.hybrid_execution.estimated_ram_mb == 2384
    assert estimate.hybrid_execution.estimated_vram_mb == 1136


def test_hybrid_estimate_with_14_gpu_layers() -> None:
    estimate = estimate_model_resources(
        _model(),
        gpu_offload_layers=14,
    )

    assert estimate.hybrid_gpu_offload_layers == 14

    assert estimate.hybrid_execution is not None
    assert estimate.hybrid_execution.estimated_ram_mb == 1760
    assert estimate.hybrid_execution.estimated_vram_mb == 1760


def test_hybrid_estimate_with_21_gpu_layers() -> None:
    estimate = estimate_model_resources(
        _model(),
        gpu_offload_layers=21,
    )

    assert estimate.hybrid_gpu_offload_layers == 21

    assert estimate.hybrid_execution is not None
    assert estimate.hybrid_execution.estimated_ram_mb == 1136
    assert estimate.hybrid_execution.estimated_vram_mb == 2384

def test_hybrid_without_gpu_memory_detects_insufficient_system_ram():
    """Report incompatibility when RAM cannot fit any hybrid allocation."""

    model = _model()
    hardware = _hardware(ram_mb=600, vram_mb=None)

    result = assess_model_compatibility(
        model,
        hardware,
        "hybrid",
    )

    assert result.status == "incompatible"
    assert result.ram_sufficient is False
    assert result.vram_sufficient is None
    assert any(
        "system RAM" in reason
        for reason in result.reasons
    )


def test_hybrid_reports_ram_as_the_limiting_resource() -> None:
    result = assess_model_compatibility(
        _model(),
        _hardware(ram_mb=600, vram_mb=8192),
        "hybrid",
    )

    assert result.status == "incompatible"
    assert result.ram_sufficient is False
    assert result.vram_sufficient is True
    assert any("system RAM" in reason for reason in result.reasons)


def test_hybrid_reports_vram_as_the_limiting_resource() -> None:
    result = assess_model_compatibility(
        _model(),
        _hardware(ram_mb=8192, vram_mb=600),
        "hybrid",
    )

    assert result.status == "incompatible"
    assert result.ram_sufficient is True
    assert result.vram_sufficient is False
    assert any("GPU memory" in reason for reason in result.reasons)


def test_hybrid_reports_when_no_common_allocation_fits() -> None:
    result = assess_model_compatibility(
        _model(),
        _hardware(ram_mb=1200, vram_mb=1200),
        "hybrid",
    )

    assert result.status == "incompatible"
    assert result.ram_sufficient is True
    assert result.vram_sufficient is True
    assert any(
        "no single hybrid allocation" in reason.lower()
        for reason in result.reasons
    )


def test_hybrid_allocation_search_is_efficient_for_large_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import backend.app.models.compatibility as compatibility_module

    original_estimator = compatibility_module.estimate_model_resources
    calls = 0

    def counted_estimator(
        model: ModelMetadata,
        gpu_offload_layers: int | None = None,
        batch_size: int = 1,
        gpu_runtime_overhead_mb: int = 0,
    ) -> ModelResourceEstimate:
        nonlocal calls
        calls += 1
        return original_estimator(
            model,
            gpu_offload_layers,
            batch_size,
            gpu_runtime_overhead_mb,
        )

    monkeypatch.setattr(
        compatibility_module,
        "estimate_model_resources",
        counted_estimator,
    )

    result = assess_model_compatibility(
        _model(layer_count=1024),
        _hardware(ram_mb=3000, vram_mb=3000),
        "hybrid",
    )

    assert result.status == "incompatible"
    assert result.ram_sufficient is True
    assert result.vram_sufficient is True

    # Binary search should need far fewer evaluations than checking
    # all 1,023 possible hybrid allocations.
    assert calls <= 15


def test_gpu_runtime_overhead_is_added_to_gpu_vram_estimate() -> None:
    estimate = estimate_model_resources(
        _model(),
        gpu_runtime_overhead_mb=512,
    )

    assert estimate.estimated_runtime_overhead_mb == 512
    assert estimate.estimated_gpu_runtime_overhead_mb == 512

    assert estimate.gpu_execution is not None
    assert estimate.gpu_execution.estimated_ram_mb == 512
    assert estimate.gpu_execution.estimated_vram_mb == 3520

    assert estimate.hybrid_execution is not None
    assert estimate.hybrid_execution.estimated_ram_mb == 1760
    assert estimate.hybrid_execution.estimated_vram_mb == 2272


def test_gpu_runtime_overhead_does_not_change_cpu_memory_estimate() -> None:
    estimate = estimate_model_resources(
        _model(),
        gpu_runtime_overhead_mb=1024,
    )

    assert estimate.cpu_execution is not None
    assert estimate.cpu_execution.estimated_ram_mb == 3008
    assert estimate.cpu_execution.estimated_vram_mb == 0


def test_gpu_runtime_overhead_rejects_negative_values() -> None:
    with pytest.raises(ValueError, match="GPU runtime overhead"):
        estimate_model_resources(
            _model(),
            gpu_runtime_overhead_mb=-1,
        )


def test_compatibility_assessment_accounts_for_gpu_runtime_overhead() -> None:
    result = assess_model_compatibility(
        _model(),
        _hardware(vram_mb=3500),
        "gpu",
        gpu_runtime_overhead_mb=512,
    )

    assert result.status == "incompatible"
    assert result.vram_sufficient is False
