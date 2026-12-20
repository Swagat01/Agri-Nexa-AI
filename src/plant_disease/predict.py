"""
Agri Nexa AI — Plant Disease Detection Inference Service
=========================================================
Performs OpenCV image preprocessing, MobileNetV2 classification (via lightweight
ONNX Runtime in production or Keras fallback), Top-3 probability ranking,
botanical knowledge lookup, and Grad-CAM saliency generation.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from src.plant_disease.gradcam import (
    compute_onnx_gradcam,
    make_gradcam_heatmap,
    overlay_gradcam,
)
from src.plant_disease.knowledge_base import get_disease_info
from src.plant_disease.preprocessing import (
    load_and_preprocess_image,
    preprocess_rgb_array,
    validate_image_bytes,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_DIR = PROJECT_ROOT / "models" / "plant_disease"


class PlantDiseasePredictor:
    """Memory-efficient, thread-safe inference engine for Agri Nexa AI Plant Disease Detection."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        with open(model_dir / "class_indices.json") as f:
            self.class_map = json.load(f)
        self.inv_class_map = {int(v): k for k, v in self.class_map.items()}

        onnx_path = model_dir / "mobilenetv2.onnx"
        weights_path = model_dir / "gradcam_weights.npz"
        keras_path = model_dir / "best_model.keras"

        self.use_onnx = False
        self.ort_session = None
        self.ort_input_name: Optional[str] = None
        self.gradcam_weights = None
        self.model = None
        self.active_artifact_path = keras_path

        if onnx_path.exists():
            try:
                import onnxruntime as ort

                self.ort_session = ort.InferenceSession(
                    str(onnx_path),
                    providers=["CPUExecutionProvider"],
                )
                self.ort_input_name = self.ort_session.get_inputs()[0].name
                if weights_path.exists():
                    loaded = np.load(weights_path)
                    self.gradcam_weights = {k: loaded[k] for k in loaded.files}
                self.use_onnx = True
                self.active_artifact_path = onnx_path
            except ImportError:
                self.use_onnx = False

        if not self.use_onnx:
            import tensorflow as tf

            self.model = tf.keras.models.load_model(keras_path)
            self.active_artifact_path = keras_path

    def _infer_from_rgb(
        self,
        rgb_array: np.ndarray,
        filename: str,
        generate_gradcam: bool = True,
    ) -> Dict[str, Any]:
        norm_img = preprocess_rgb_array(rgb_array, target_size=(224, 224), normalize=True)
        batch = np.expand_dims(norm_img, axis=0).astype(np.float32)

        gradcam_rgb = None

        if self.use_onnx and self.ort_session is not None:
            conv1_out, out_relu_out, dense_out, preds_batch = self.ort_session.run(
                None, {self.ort_input_name: batch}
            )
            preds = preds_batch[0]
            pred_idx = int(np.argmax(preds))

            if generate_gradcam and self.gradcam_weights is not None:
                try:
                    heatmap = compute_onnx_gradcam(
                        conv1_out, out_relu_out, dense_out, preds_batch, self.gradcam_weights, pred_idx
                    )
                    gradcam_rgb = overlay_gradcam(norm_img, heatmap, alpha=0.42)
                except Exception:
                    gradcam_rgb = None
        else:
            preds = self.model.predict(batch, verbose=0)[0]
            pred_idx = int(np.argmax(preds))

            if generate_gradcam:
                try:
                    heatmap = make_gradcam_heatmap(batch, self.model, pred_index=pred_idx)
                    gradcam_rgb = overlay_gradcam(norm_img, heatmap, alpha=0.42)
                except Exception:
                    gradcam_rgb = None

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
