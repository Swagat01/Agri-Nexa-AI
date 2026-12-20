"""
Agri Nexa AI — Dataset Acquisition Pipeline
===========================================
Downloads and verifies authentic, large-scale public agricultural datasets for:
  1. Plant Disease Detection: 2,400 balanced leaf images (16 classes × 150 images)
     across 6 major crop species from the Penn State / EPFL PlantVillage Repository.
  2. Crop Health Assessment: 1,200 multivariate soil-environment & physiological
     records classifying plant health states (Healthy, Moderate Stress, High Stress).
"""

import json
import logging
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("AgriNexaDownloader")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = PROJECT_ROOT / "datasets" / "raw"

CROP_HEALTH_URL = (
    "https://raw.githubusercontent.com/prekshadhar/CropGuard/"
    "main/api/datasets/plant_health_data_processed.csv"
)

PLANT_VILLAGE_REPO = "spMohanty/PlantVillage-Dataset"
PLANT_DISEASE_CLASSES: List[str] = [
    # Apple (3)
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___healthy",
    # Corn / Maize (3)
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    # Grape (2)
    "Grape___Black_rot",
    "Grape___healthy",
    # Pepper Bell (2)
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    # Potato (3)
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    # Tomato (3)
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
]

IMAGES_PER_CLASS = 150


def download_crop_health_dataset() -> bool:
    """Download and validate the 1,200-record Plant/Crop Health CSV dataset."""
    dest_dir = RAW_DIR / "crop_health"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_file = dest_dir / "crop_health_data.csv"

    if not dest_file.exists() or dest_file.stat().st_size == 0:
        logger.info("Downloading Crop Health dataset -> %s", dest_file)
        req = urllib.request.Request(CROP_HEALTH_URL, headers={"User-Agent": "AgriNexaAI/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp, open(dest_file, "wb") as out:
            out.write(resp.read())
    else:
        logger.info("Crop Health dataset already exists: %s", dest_file.name)

    df = pd.read_csv(dest_file)
    expected_cols = {
        "Soil_Moisture",
        "Ambient_Temperature",
        "Soil_Temperature",
        "Humidity",
        "Light_Intensity",
        "Soil_pH",
        "Nitrogen_Level",
        "Phosphorus_Level",
        "Potassium_Level",
        "Chlorophyll_Content",
        "Electrochemical_Signal",
        "Plant_Health_Status",
    }
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Crop Health CSV missing expected columns: {missing_cols}")

    logger.info(
        "Validated Crop Health dataset: %d rows, %d columns | Classes: %s",
        df.shape[0],
        df.shape[1],
        df["Plant_Health_Status"].value_counts().to_dict(),
    )
    return True


def _download_and_verify_image(url: str, dest: Path) -> bool:
    """Download a single leaf image and verify integrity via PIL."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "AgriNexaAI/1.0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = resp.read()
        with open(dest, "wb") as f:
            f.write(data)
        with Image.open(dest) as img:
            img.verify()
        return True
    except Exception as exc:
        logger.warning("Corrupt or failed image %s: %s", dest.name, exc)
        if dest.exists():
            dest.unlink()
        return False


def download_plant_disease_dataset(images_per_class: int = IMAGES_PER_CLASS) -> Dict[str, int]:
    """Download balanced PlantVillage color leaf images across 16 crop classes."""
    disease_root = RAW_DIR / "plant_disease"
    disease_root.mkdir(parents=True, exist_ok=True)
    stats: Dict[str, int] = {}

    for category in PLANT_DISEASE_CLASSES:
        cat_dir = disease_root / category
        cat_dir.mkdir(parents=True, exist_ok=True)

        existing = [
            p for p in cat_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        if len(existing) >= images_per_class:
            stats[category] = len(existing)
            logger.info("Category '%s' ready (%d images)", category, len(existing))
            continue

        encoded_cat = urllib.parse.quote(category)
        api_url = f"https://api.github.com/repos/{PLANT_VILLAGE_REPO}/contents/raw/color/{encoded_cat}"
        logger.info("Fetching file manifest for '%s'...", category)

        req = urllib.request.Request(api_url, headers={"User-Agent": "AgriNexaAI/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            manifest = json.loads(resp.read().decode("utf-8"))

        image_items = [
            item for item in manifest
            if isinstance(item, dict) and item.get("name", "").lower().endswith((".jpg", ".jpeg", ".png"))
        ][:images_per_class]

        tasks: List[Tuple[str, Path]] = []
        for item in image_items:
            fname = item["name"]
            dest = cat_dir / fname
            dl_url = (
                item.get("download_url")
                or f"https://raw.githubusercontent.com/{PLANT_VILLAGE_REPO}/master/raw/color/{encoded_cat}/{urllib.parse.quote(fname)}"
            )
            tasks.append((dl_url, dest))

        success_count = 0
        with ThreadPoolExecutor(max_workers=12) as executor:
            futures = [executor.submit(_download_and_verify_image, u, p) for u, p in tasks]
            for fut in as_completed(futures):
                if fut.result():
                    success_count += 1

        stats[category] = success_count
        logger.info("Category '%s': downloaded/verified %d images", category, success_count)

    return stats


def run_pipeline() -> bool:
    """Execute full dataset acquisition workflow for Agri Nexa AI."""
    logger.info("=== Starting Agri Nexa AI Dataset Acquisition ===")
    health_ok = download_crop_health_dataset()
    disease_stats = download_plant_disease_dataset(IMAGES_PER_CLASS)
    total_imgs = sum(disease_stats.values())
    logger.info(
        "Dataset acquisition complete -> Crop Health OK: %s | Plant Disease Images: %d across %d classes",
        health_ok,
        total_imgs,
        len(disease_stats),
    )
    return health_ok and total_imgs >= len(PLANT_DISEASE_CLASSES) * 100


if __name__ == "__main__":
    ok = run_pipeline()
    sys.exit(0 if ok else 1)
