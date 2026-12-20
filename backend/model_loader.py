"""
Agri Nexa AI — Singleton In-Memory Model Registry
=================================================
Loads the serialized Crop Health ML pipeline and MobileNetV2 Plant Disease
Deep Learning model once on startup and reports individual loading states.
"""

import json
import logging
from typing import Any, Dict, Optional

from backend.config import settings
from backend.schemas import ModelStatusDetail
from src.crop_health.predict import CropHealthPredictor
from src.plant_disease.predict import PlantDiseasePredictor

logger = logging.getLogger("agrinexa.loader")


class ModelRegistry:
    def __init__(self) -> None:
        self.crop_health_predictor: Optional[CropHealthPredictor] = None
        self.plant_disease_predictor: Optional[PlantDiseasePredictor] = None
        self.crop_health_summary: Dict[str, Any] = {}
        self.plant_disease_summary: Dict[str, Any] = {}
        self.status: Dict[str, ModelStatusDetail] = {}

    @property
    def is_all_loaded(self) -> bool:
        return bool(self.status) and all(m.is_loaded for m in self.status.values())

    def load_all(self) -> None:
        """Load both Agri Nexa AI inference pipelines into memory."""
        # 1. Crop Health Model
        crop_path = settings.CROP_HEALTH_MODEL_DIR / "best_model.joblib"
        try:
            self.crop_health_predictor = CropHealthPredictor(settings.CROP_HEALTH_MODEL_DIR)
            summary_p = settings.CROP_HEALTH_MODEL_DIR / "training_summary.json"
            if summary_p.exists():
                with open(summary_p) as f:
                    self.crop_health_summary = json.load(f)
            algo_name = self.crop_health_summary.get("champion_model", "Random Forest").replace("_", " ")
            self.status["crop_health"] = ModelStatusDetail(
                is_loaded=True,
                model_name=algo_name,
                artifact_path=str(crop_path.relative_to(settings.BASE_DIR)),
            )
            logger.info("Loaded Crop Health model (%s)", algo_name)
        except Exception as exc:
            logger.error("Failed loading Crop Health model: %s", exc)
            self.crop_health_predictor = None
            self.status["crop_health"] = ModelStatusDetail(
                is_loaded=False,
                model_name="Random Forest Classifier",
                artifact_path=str(crop_path.relative_to(settings.BASE_DIR)),
                error=str(exc),
            )

        # 2. Plant Disease Model
        disease_path = settings.PLANT_DISEASE_MODEL_DIR / "best_model.keras"
        try:
            self.plant_disease_predictor = PlantDiseasePredictor(settings.PLANT_DISEASE_MODEL_DIR)
            summary_p = settings.PLANT_DISEASE_MODEL_DIR / "training_summary.json"
            if summary_p.exists():
                with open(summary_p) as f:
                    self.plant_disease_summary = json.load(f)
            runtime_path = self.plant_disease_predictor.active_artifact_path
            self.status["plant_disease"] = ModelStatusDetail(
                is_loaded=True,
                model_name="MobileNetV2 Transfer Learning + Grad-CAM",
                artifact_path=str(runtime_path.relative_to(settings.BASE_DIR)),
            )
            logger.info("Loaded Plant Disease MobileNetV2 model (%s)", runtime_path.name)
        except Exception as exc:
            logger.error("Failed loading Plant Disease model: %s", exc)
            self.plant_disease_predictor = None
            self.status["plant_disease"] = ModelStatusDetail(
                is_loaded=False,
                model_name="MobileNetV2 Transfer Learning",
                artifact_path=str(disease_path.relative_to(settings.BASE_DIR)),
                error=str(exc),
            )

    def cleanup(self) -> None:
        self.crop_health_predictor = None
        self.plant_disease_predictor = None
        self.status.clear()


registry = ModelRegistry()
