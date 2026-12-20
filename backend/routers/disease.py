"""
Agri Nexa AI — Plant Disease Detection Router
"""

import base64
from pathlib import Path

import cv2
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from backend.config import settings
from backend.model_loader import registry
from backend.schemas import PlantDiseaseResponse
from src.plant_disease.preprocessing import ALLOWED_EXTENSIONS

router = APIRouter(prefix="/disease-detection", tags=["Plant Disease Detection"])


@router.post(
    "",
    response_model=PlantDiseaseResponse,
    status_code=status.HTTP_200_OK,
    summary="Detect Plant Leaf Disease & Generate Grad-CAM Heatmap",
)
async def detect_plant_disease(
    file: UploadFile = File(..., description="Leaf photograph (JPG, JPEG, PNG, WEBP <= 10MB)"),
    generate_gradcam: bool = Form(True, description="Include Base64 Grad-CAM saliency overlay"),
) -> PlantDiseaseResponse:
    """Classify foliar leaf images using MobileNetV2 and return Grad-CAM visual attention map."""
    if registry.plant_disease_predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Plant Disease Detection model is currently unavailable.",
        )

    filename = file.filename or "upload.jpg"
    suffix = Path(filename).suffix.lower()
    if suffix and suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{suffix}'. Allowed extensions: {sorted(ALLOWED_EXTENSIONS)}",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image file is empty (0 bytes).",
        )
    if len(raw_bytes) > settings.MAX_IMAGE_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 10 MB maximum file size limit.",
        )

    try:
        res = await run_in_threadpool(
            registry.plant_disease_predictor.predict_bytes,
            raw_bytes,
            filename,
            generate_gradcam,
        )
    except ValueError as val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))

    gradcam_b64 = None
    gradcam_rgb = res.pop("gradcam_rgb", None)
    if gradcam_rgb is not None:
        bgr = cv2.cvtColor(gradcam_rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".png", bgr)
        if ok:
            gradcam_b64 = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("utf-8")

    return PlantDiseaseResponse(**res, gradcam_base64=gradcam_b64)
