"""
Agri Nexa AI — Crop Health Prediction & Diagnostic Engine
=========================================================
Predicts Crop Health Status (Healthy, Moderate Stress, High Stress) from 11 soil
and physiological indicators, computes deviation from healthy field baselines, and
returns clear agronomic intervention advice.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_DIR = PROJECT_ROOT / "models" / "crop_health"

FEATURE_COLS: List[str] = [
    "soil_moisture",
    "ambient_temperature",
    "soil_temperature",
    "humidity",
    "light_intensity",
    "soil_ph",
    "nitrogen_level",
    "phosphorus_level",
    "potassium_level",
    "chlorophyll_content",
    "electrochemical_signal",
]

FEATURE_LABELS: Dict[str, str] = {
    "soil_moisture": "Soil Moisture (%)",
    "ambient_temperature": "Ambient Temperature (°C)",
    "soil_temperature": "Soil Temperature (°C)",
    "humidity": "Relative Humidity (%)",
    "light_intensity": "Light Intensity (Lux)",
    "soil_ph": "Soil pH",
    "nitrogen_level": "Nitrogen (mg/kg)",
    "phosphorus_level": "Phosphorus (mg/kg)",
    "potassium_level": "Potassium (mg/kg)",
    "chlorophyll_content": "Chlorophyll (mg/m²)",
    "electrochemical_signal": "Electrochemical Signal (mV)",
}


def diagnose_stress_factors(
    inputs: Dict[str, float],
    baseline: Dict[str, Dict[str, float]],
    predicted_status: str,
) -> Dict[str, Any]:
    """Identify physiological stress factors and recommend tailored soil/irrigation care."""
    factors: List[str] = []
    actions: List[str] = []

    moisture = inputs["soil_moisture"]
    nitrogen = inputs["nitrogen_level"]
    phosphorus = inputs["phosphorus_level"]
    potassium = inputs["potassium_level"]
    ph = inputs["soil_ph"]
    chlorophyll = inputs["chlorophyll_content"]

    if moisture < 20.0:
        factors.append(f"Critically low soil moisture ({moisture:.1f}% < 20%) indicating root-zone drought stress.")
        actions.append("Initiate scheduled drip or furrow irrigation to restore root-zone moisture to 28–38%.")
    elif moisture < 30.0:
        factors.append(f"Sub-optimal soil moisture ({moisture:.1f}% in 20–30% caution zone).")
        actions.append("Monitor evapotranspiration closely and apply light supplemental irrigation with organic mulching.")

    if nitrogen < 15.0:
        factors.append(f"Severe nitrogen deficiency ({nitrogen:.1f} mg/kg < 15 mg/kg), risking chlorosis and stunted vigor.")
        actions.append("Apply split nitrogen side-dressing (or organic compost/vermicompost) guided by local soil extension dosage.")
    elif nitrogen < 20.0:
        factors.append(f"Marginal nitrogen reserve ({nitrogen:.1f} mg/kg < 20 mg/kg).")
        actions.append("Schedule balanced vegetative nitrogen replenishment at next irrigation cycle.")

    if ph < 5.8:
        factors.append(f"Acidic soil reaction (pH {ph:.2f} < 5.8), which can restrict macronutrient uptake.")
        actions.append("Consider agricultural lime amendment after confirming soil buffer pH via lab assay.")
    elif ph > 7.4:
        factors.append(f"Alkaline soil reaction (pH {ph:.2f} > 7.4), potentially locking out micronutrients like iron and zinc.")
        actions.append("Incorporate organic matter or elemental sulfur amendments to gradually buffer root-zone pH.")

    if phosphorus < 18.0:
        factors.append(f"Low available phosphorus ({phosphorus:.1f} mg/kg), limiting root proliferation.")
        actions.append("Supplement phosphate nutrition around root feeding zones.")
    if potassium < 18.0:
        factors.append(f"Low available potassium ({potassium:.1f} mg/kg), reducing stomatal water regulation.")
        actions.append("Apply potash supplementation to strengthen osmotic stress tolerance.")
    if chlorophyll < 26.0:
        factors.append(f"Reduced foliar chlorophyll index ({chlorophyll:.1f} mg/m²), signaling impaired photosynthetic efficiency.")

    if not factors:
        if predicted_status == "Healthy":
            factors.append("Soil moisture, macronutrients, pH, and chlorophyll activity fall within balanced vigorous bounds.")
            actions.append("Maintain current irrigation schedule, preventive scouting, and seasonal organic matter replenishment.")
        else:
            factors.append("Combined micro-environmental and nutrient interactions indicate mild physiological strain.")
            actions.append("Verify moisture sensors and conduct targeted leaf-tissue nutrient inspection.")

    return {
        "stress_factors": factors,
        "recommended_actions": actions,
    }


class CropHealthPredictor:
    """Inference wrapper for serialized Agri Nexa AI Crop Health estimator."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        self.model = joblib.load(model_dir / "best_model.joblib")
        self.scaler = joblib.load(model_dir / "scaler.joblib")
        self.encoder = joblib.load(model_dir / "label_encoder.joblib")
        with open(model_dir / "healthy_baseline.json") as f:
            self.baseline = json.load(f)
        with open(model_dir / "training_summary.json") as f:
            self.summary = json.load(f)
        self.uses_scaled = bool(self.summary.get("uses_scaled", False))

    def predict(self, inputs: Dict[str, float]) -> Dict[str, Any]:
        """Run Crop Health prediction and compute radar/health diagnostics."""
        vec = np.array([[float(inputs[col]) for col in FEATURE_COLS]], dtype=np.float64)
        vec_in = self.scaler.transform(vec) if self.uses_scaled else vec

        pred_idx = int(self.model.predict(vec_in)[0])
        status_label = str(self.encoder.inverse_transform([pred_idx])[0])

        probs = self.model.predict_proba(vec_in)[0]
        candidates = []
        for idx in np.argsort(probs)[::-1]:
            candidates.append({
                "status": str(self.encoder.inverse_transform([int(idx)])[0]),
                "probability_percentage": round(float(probs[idx]) * 100.0, 2),
            })

        confidence_pct = round(float(probs[pred_idx]) * 100.0, 2)
        diag = diagnose_stress_factors(inputs, self.baseline, status_label)

        # Normalize key parameters against Healthy Mean (100% = healthy baseline) for Radar Chart
        radar_keys = [
            "soil_moisture",
            "nitrogen_level",
            "phosphorus_level",
            "potassium_level",
            "chlorophyll_content",
            "soil_ph",
        ]
        radar_comparison = {}
        for k in radar_keys:
            h_mean = self.baseline[k]["healthy_mean"]
            radar_comparison[FEATURE_LABELS[k]] = {
                "user_value": round(float(inputs[k]), 2),
                "healthy_baseline": h_mean,
                "percent_of_healthy": round((float(inputs[k]) / h_mean) * 100.0, 1) if h_mean > 0 else 100.0,
            }

        # Compute clean 0-100 composite Crop Vitality Score directly from Healthy probability + key threshold compliance
        healthy_idx = list(self.encoder.classes_).index("Healthy")
        vitality_score = round(float(probs[healthy_idx]) * 100.0, 1)

        return {
            "health_status": status_label,
            "confidence_percentage": confidence_pct,
            "vitality_score": vitality_score,
            "status_probabilities": candidates,
            "stress_factors": diag["stress_factors"],
            "recommended_actions": diag["recommended_actions"],
            "radar_comparison": radar_comparison,
            "input_features": {k: round(float(inputs[k]), 2) for k in FEATURE_COLS},
            "advisory_disclaimer": (
                "Note: Crop health status estimates rely on empirical sensor parameters and do not replace "
                "certified laboratory soil testing or field inspection by a qualified agronomist."
            ),
        }
