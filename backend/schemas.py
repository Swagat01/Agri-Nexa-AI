"""
Agri Nexa AI — Pydantic v2 API Contracts
========================================
Strict request and response validation schemas for Plant Disease Detection
and Crop Health Assessment.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ModelStatusDetail(BaseModel):
    is_loaded: bool
    model_name: str
    artifact_path: str
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    models: Dict[str, ModelStatusDetail]


class RootResponse(BaseModel):
    project_name: str
    version: str
    description: str
    documentation_url: str
    health_check_url: str
    api_endpoints: Dict[str, str]


class ErrorResponse(BaseModel):
    status_code: int
    error: str
    detail: Any


# --- Module 1: Crop Health Assessment ---
class CropHealthRequest(BaseModel):
    soil_moisture: float = Field(..., ge=0.0, le=100.0, description="Soil Moisture (%)")
    ambient_temperature: float = Field(..., ge=-10.0, le=60.0, description="Ambient Temperature (°C)")
    soil_temperature: float = Field(..., ge=-10.0, le=55.0, description="Soil Temperature (°C)")
    humidity: float = Field(..., ge=0.0, le=100.0, description="Relative Humidity (%)")
    light_intensity: float = Field(..., ge=0.0, le=2000.0, description="Light Intensity (Lux)")
    soil_ph: float = Field(..., ge=0.0, le=14.0, description="Soil pH (0–14)")
    nitrogen_level: float = Field(..., ge=0.0, le=300.0, description="Soil Nitrogen (mg/kg)")
    phosphorus_level: float = Field(..., ge=0.0, le=300.0, description="Soil Phosphorus (mg/kg)")
    potassium_level: float = Field(..., ge=0.0, le=300.0, description="Soil Potassium (mg/kg)")
    chlorophyll_content: float = Field(..., ge=0.0, le=100.0, description="Chlorophyll Content (mg/m²)")
    electrochemical_signal: float = Field(..., ge=0.0, le=10.0, description="Electrochemical Stress Signal (mV)")


class HealthStatusProbability(BaseModel):
    status: str
    probability_percentage: float


class CropHealthResponse(BaseModel):
    health_status: str
    confidence_percentage: float
    vitality_score: float
    status_probabilities: List[HealthStatusProbability]
    stress_factors: List[str]
    recommended_actions: List[str]
    radar_comparison: Dict[str, Dict[str, Any]]
    input_features: Dict[str, float]
    advisory_disclaimer: str


# --- Module 2: Plant Disease Detection ---
class DiseaseCandidate(BaseModel):
    crop: str
    disease: str
    condition: str
    probability_percentage: float


class PlantDiseaseResponse(BaseModel):
    image_filename: str
    crop: str
    disease_name: str
    condition: str
    pathogen: str
    confidence_percentage: float
    top_3_predictions: List[DiseaseCandidate]
    symptoms: str
    preventive_guidance: str
    low_confidence_warning: Optional[str] = None
    gradcam_base64: Optional[str] = None
    diagnostic_disclaimer: str
