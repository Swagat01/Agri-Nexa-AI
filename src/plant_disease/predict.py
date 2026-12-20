"""
Agri Nexa AI — Plant Disease Detection Inference Service
=========================================================
Performs OpenCV image preprocessing, MobileNetV2 classification, Top-3
probability ranking, botanical knowledge lookup, and Grad-CAM saliency generation.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import cv2
import numpy as np
import tensorflow as tf

from src.plant_disease.gradcam import make_gradcam_heatmap, overlay_gradcam
from src.plant_disease.knowledge_base import get_disease_info
from src.plant_disease.preprocessing import (
    load_and_preprocess_image,
    preprocess_rgb_array,
    validate_image_bytes,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_DIR = PROJECT_ROOT / "models" / "plant_disease"


class PlantDiseasePredictor:
    """Thread-safe inference engine for Agri Nexa AI Plant Disease Detection."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        self.model = tf.keras.models.load_model(model_dir / "best_model.keras")
        with open(model_dir / "class_indices.json") as f:
            self.class_map = json.load(f)
        self.inv_class_map = {int(v): k for k, v in self.class_map.items()}

    def _infer_from_rgb(
        self,
        rgb_array: np.ndarray,
        filename: str,
        generate_gradcam: bool = True,
    ) -> Dict[str, Any]:
        norm_img = preprocess_rgb_array(rgb_array, target_size=(224, 224), normalize=True)
        batch = np.expand_dims(norm_img, axis=0)

        preds = self.model.predict(batch, verbose=0)[0]
        pred_idx = int(np.argmax(preds))
        confidence = float(preds[pred_idx])
        top_cat = self.inv_class_map[pred_idx]
        top_info = get_disease_info(top_cat)

        top_3 = []
        for idx in np.argsort(preds)[::-1][:3]:
            c_name = self.inv_class_map[int(idx)]
            c_info = get_disease_info(c_name)
            top_3.append({
                "crop": c_info["crop"],
                "disease": c_info["disease"],
                "condition": c_info["condition"],
                "probability_percentage": round(float(preds[idx]) * 100.0, 2),
            })

        gradcam_rgb = None
        if generate_gradcam:
            try:
                heatmap = make_gradcam_heatmap(batch, self.model, pred_index=pred_idx)
                gradcam_rgb = overlay_gradcam(norm_img, heatmap, alpha=0.42)
            except Exception:
                gradcam_rgb = None

        conf_pct = round(confidence * 100.0, 2)
        low_conf_warning = None
        if conf_pct < 60.0:
            low_conf_warning = (
                f"Low diagnostic confidence ({conf_pct:.1f}%). Please capture a clearer, well-lit close-up "
                "photo focusing directly on the leaf blade and verify with a local agronomist."
            )

        return {
            "image_filename": filename,
            "crop": top_info["crop"],
            "disease_name": top_info["disease"],
            "condition": top_info["condition"],
            "pathogen": top_info["pathogen"],
            "confidence_percentage": conf_pct,
            "top_3_predictions": top_3,
            "symptoms": top_info["symptoms"],
            "preventive_guidance": top_info["prevention"],
            "low_confidence_warning": low_conf_warning,
            "gradcam_rgb": gradcam_rgb,
            "diagnostic_disclaimer": (
                "Notice: AI-assisted pathology predictions are empirical decision-support estimates and do not "
                "replace laboratory diagnostic confirmation by a certified plant pathologist."
            ),
        }

    def predict_bytes(
        self,
        image_bytes: bytes,
        filename: str = "upload.jpg",
        generate_gradcam: bool = True,
    ) -> Dict[str, Any]:
        """Validate and classify raw image bytes in memory."""
        rgb = validate_image_bytes(image_bytes, filename=filename)
        return self._infer_from_rgb(rgb, filename=filename, generate_gradcam=generate_gradcam)

    def predict_file(
        self,
        image_path: Union[str, Path],
        generate_gradcam: bool = True,
    ) -> Dict[str, Any]:
        """Validate and classify an image file on disk."""
        p = Path(image_path)
        norm_img = load_and_preprocess_image(p, target_size=(224, 224), normalize=True)
        return self._infer_from_rgb((norm_img * 255).astype(np.uint8), filename=p.name, generate_gradcam=generate_gradcam)
