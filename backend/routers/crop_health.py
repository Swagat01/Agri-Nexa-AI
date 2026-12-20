"""
Agri Nexa AI — Crop Health Assessment Router
"""

from fastapi import APIRouter, HTTPException, status
from starlette.concurrency import run_in_threadpool

from backend.model_loader import registry
from backend.schemas import CropHealthRequest, CropHealthResponse

router = APIRouter(prefix="/crop-health", tags=["Crop Health Assessment"])


@router.post(
    "",
    response_model=CropHealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Assess Crop Health Status & Nutrient Balance",
)
async def predict_crop_health(payload: CropHealthRequest) -> CropHealthResponse:
    """Predict Healthy / Moderate Stress / High Stress and compute agronomic advisories."""
    if registry.crop_health_predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Crop Health ML model is currently unavailable.",
        )

    result = await run_in_threadpool(registry.crop_health_predictor.predict, payload.model_dump())
    return CropHealthResponse(**result)
