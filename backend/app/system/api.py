"""System hardware and resource assessment endpoints."""

from fastapi import APIRouter

from backend.app.system.hardware import HardwareReport, detect_hardware
from backend.app.system.resource_assessor import assess_resources
from backend.app.system.schemas import (
    ResourceAssessmentRequest,
    ResourceAssessmentResponse,
)

router = APIRouter(prefix="/api/v1/system", tags=["system"])


@router.get("/hardware")
def hardware_report() -> HardwareReport:
    """Return best-effort hardware information for the current machine."""

    return detect_hardware()


@router.post("/resources/assess", response_model=ResourceAssessmentResponse)
def resource_assessment(
    request: ResourceAssessmentRequest,
) -> ResourceAssessmentResponse:
    """Estimate whether the current machine has enough resources for a model."""

    return assess_resources(request, detect_hardware())
