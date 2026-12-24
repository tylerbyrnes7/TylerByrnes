"""Tests for hardware reporting and quality-preserving resource assessment."""

from backend.app.system.hardware import GPUInfo, HardwareReport
from backend.app.system.resource_assessor import assess_resources
from backend.app.system.schemas import ResourceAssessmentRequest


def _hardware(*, available_ram_mb: int = 8192, gpu_free_mb: int = 4096) -> HardwareReport:
    return HardwareReport(
        operating_system="TestOS",
        operating_system_version="1",
        architecture="x86_64",
        python_version="3.13",
        cpu_name="Test CPU",
        logical_cpu_count=8,
        physical_cpu_count=4,
        total_ram_mb=16384,
        available_ram_mb=available_ram_mb,
        storage_total_gb=500,
        storage_free_gb=200,
        gpus=[
            GPUInfo(
                name="Test GPU",
                vendor="Test",
                total_memory_mb=8192,
                free_memory_mb=gpu_free_mb,
                detection_method="test",
            )
        ],
    )


def test_assessment_reports_likely_fit_without_changing_quality() -> None:
    result = assess_resources(
        ResourceAssessmentRequest(
            model_id="test-model",
            required_ram_mb=2048,
            required_vram_mb=2048,
        ),
        _hardware(),
    )

    assert result.status == "likely_fit"
    assert result.quality_preserved is True
    assert result.advisory_only is True


def test_assessment_reports_gpu_constraint_instead_of_downgrading() -> None:
    result = assess_resources(
        ResourceAssessmentRequest(
            model_id="large-model",
            required_ram_mb=2048,
            required_vram_mb=7000,
        ),
        _hardware(gpu_free_mb=4096),
    )

    assert result.status == "gpu_memory_constraint"
    assert result.quality_preserved is True
    assert any("Do not automatically substitute" in note for note in result.notes)


def test_assessment_reports_system_memory_constraint() -> None:
    result = assess_resources(
        ResourceAssessmentRequest(model_id="ram-heavy", required_ram_mb=8000),
        _hardware(available_ram_mb=2048),
    )

    assert result.status == "system_memory_constraint"
    assert result.ram_sufficient is False
