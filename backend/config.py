"""
Agri Nexa AI — Backend Configuration
====================================
Centralizes project paths, API metadata, CORS origins, and upload limits.
"""

import os
from pathlib import Path
from typing import List


class Settings:
    PROJECT_NAME: str = "Agri Nexa AI"
    PROJECT_TITLE: str = "Agri Nexa AI — Intelligent Plant Disease Detection & Crop Health Platform"
    VERSION: str = "1.0.0"
    API_V1_PREFIX: str = "/api/v1"
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"

    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    MODELS_DIR: Path = BASE_DIR / "models"
    REPORTS_DIR: Path = BASE_DIR / "reports"

    CROP_HEALTH_MODEL_DIR: Path = MODELS_DIR / "crop_health"
    PLANT_DISEASE_MODEL_DIR: Path = MODELS_DIR / "plant_disease"

    MAX_IMAGE_UPLOAD_BYTES: int = 10 * 1024 * 1024  # 10 MB

    ALLOWED_ORIGINS: List[str] = [
        o.strip()
        for o in os.getenv(
            "ALLOWED_ORIGINS",
            "http://localhost:8501,http://127.0.0.1:8501,http://localhost:3000,http://127.0.0.1:3000,http://localhost:5500,http://127.0.0.1:5500,http://127.0.0.1:8000",
        ).split(",")
        if o.strip()
    ]
    ALLOWED_ORIGIN_REGEX: str = os.getenv(
        "ALLOWED_ORIGIN_REGEX",
        r"https://.*\.vercel\.app",
    )


settings = Settings()
