"""
Agri Nexa AI — FastAPI Application Entry Point
===============================================
Provides validated REST endpoints for Plant Disease Detection (MobileNetV2 + Grad-CAM)
and Crop Health Assessment (Random Forest) with single-pass startup model caching.
"""

import logging
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import settings
from backend.model_loader import registry
from backend.routers import crop_health, disease
from backend.schemas import HealthResponse, RootResponse
from src.plant_disease.knowledge_base import DISEASE_KNOWLEDGE_BASE

logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("agrinexa.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Agri Nexa AI backend services...")
    registry.load_all()
    yield
    logger.info("Shutting down Agri Nexa AI backend services...")
    registry.cleanup()


app = FastAPI(
    title=settings.PROJECT_NAME,
    description=settings.PROJECT_TITLE,
    version=settings.VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

origins = settings.ALLOWED_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_origin_regex=settings.ALLOWED_ORIGIN_REGEX or None,
    allow_credentials=False if "*" in origins else True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _format_error(code: int, message: str, detail: Any) -> Dict[str, Any]:
    return {"status_code": code, "error": message, "detail": detail}


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    formatted = [" -> ".join(str(p) for p in e.get("loc", [])) + f": {e.get('msg')}" for e in exc.errors()]
    return JSONResponse(
        status_code=422,
        content=_format_error(422, "Input validation failed", formatted),
    )


@app.exception_handler(HTTPException)
async def http_exc_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content=_format_error(exc.status_code, str(exc.detail), exc.detail),
    )


@app.exception_handler(Exception)
async def unhandled_exc_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error at %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content=_format_error(500, "Internal server error", str(exc) if settings.DEBUG else "Contact administrator."),
    )


@app.get("/", response_model=RootResponse, tags=["System"], summary="Gateway Overview")
async def root() -> RootResponse:
    p = settings.API_V1_PREFIX
    return RootResponse(
        project_name=settings.PROJECT_NAME,
        version=settings.VERSION,
        description=settings.PROJECT_TITLE,
        documentation_url="/docs",
        health_check_url="/health",
        api_endpoints={
            "crop_health": f"{p}/crop-health",
            "disease_detection": f"{p}/disease-detection",
            "model_analytics": f"{p}/analytics",
        },
    )


@app.get("/health", response_model=HealthResponse, tags=["System"], summary="System & Model Health")
async def health_check() -> HealthResponse:
    overall = "healthy" if registry.is_all_loaded else "degraded"
    return HealthResponse(
        status=overall,
        timestamp=datetime.now(timezone.utc).isoformat(),
        models=registry.status,
    )


@app.get(f"{settings.API_V1_PREFIX}/analytics", tags=["System"], summary="Verified Model & Dataset Metrics")
async def get_model_analytics() -> Dict[str, Any]:
    """Expose actual verified training & evaluation summaries for presentation and transparency."""
    return {
        "crop_health": registry.crop_health_summary,
        "plant_disease": registry.plant_disease_summary,
    }


@app.get(f"{settings.API_V1_PREFIX}/care-guide", tags=["Agronomy"], summary="Supported Crops & Disease Care Reference")
async def get_care_guide() -> Dict[str, Any]:
    """Expose structured crop pathology symptoms and preventive care guide."""
    return {
        "total_conditions": len(DISEASE_KNOWLEDGE_BASE),
        "conditions": list(DISEASE_KNOWLEDGE_BASE.values()),
    }


app.include_router(crop_health.router, prefix=settings.API_V1_PREFIX)
app.include_router(disease.router, prefix=settings.API_V1_PREFIX)
