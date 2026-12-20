"""
Agri Nexa AI — Frontend Theme, Palette & Settings
================================================
"""

import os
from pathlib import Path

FRONTEND_DIR = Path(__file__).resolve().parent
ASSETS_DIR = FRONTEND_DIR / "assets"
CSS_FILE = ASSETS_DIR / "styles.css"

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

PALETTE = {
    "forest_green": "#173D2B",
    "sage_green": "#7D9B79",
    "fresh_green": "#B5D8A5",
    "soft_ivory": "#F7F8F4",
    "white": "#FFFFFF",
    "deep_charcoal": "#202722",
    "muted_grey": "#6E7B72",
    "alert_red": "#C62828",
    "warn_amber": "#E65100",
}
