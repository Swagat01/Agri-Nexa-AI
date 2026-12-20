"""
Agri Nexa AI — Comprehensive Unit & End-to-End Integration Test Suite
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.model_loader import registry
from frontend.api_client import AgriNexaAPIClient
from frontend.components.charts import plot_health_radar, plot_probability_bars, plot_vitality_gauge
from frontend.config import CSS_FILE, PALETTE
from src.plant_disease.preprocessing import validate_image_bytes

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_textured_leaf_png_bytes() -> bytes:
    """Create a synthetic textured leaf-like PNG byte buffer for API tests."""
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    img[:, :] = (40, 120, 45)
    cv2.circle(img, (112, 112), 55, (140, 95, 35), -1)
    cv2.line(img, (20, 112), (204, 112), (70, 175, 70), 3)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return buf.tobytes()


# ==============================================================================
# 1. Data Integrity & Zero-Leakage Tests
# ==============================================================================

def test_crop_health_dataset_and_splits():
    proc = PROJECT_ROOT / "datasets" / "processed" / "crop_health"
    train_df = pd.read_csv(proc / "train.csv")
    test_df = pd.read_csv(proc / "test.csv")
    assert len(train_df) == 960
    assert len(test_df) == 240
    assert train_df.isnull().sum().sum() == 0
    assert test_df.isnull().sum().sum() == 0


def test_plant_disease_manifests_no_leakage():
    proc = PROJECT_ROOT / "datasets" / "processed" / "plant_disease"
    tr = pd.read_csv(proc / "manifest_train.csv")
    va = pd.read_csv(proc / "manifest_val.csv")
    te = pd.read_csv(proc / "manifest_test.csv")

    assert len(tr) + len(va) + len(te) >= 2400
    assert set(tr["filepath"]).isdisjoint(set(va["filepath"]))
    assert set(tr["filepath"]).isdisjoint(set(te["filepath"]))
    assert set(va["filepath"]).isdisjoint(set(te["filepath"]))

    with open(proc / "class_indices.json") as f:
        cls_map = json.load(f)
    assert len(cls_map) == 16


# ==============================================================================
# 2. Image Validation & Safeguard Tests
# ==============================================================================

def test_image_validation_guards():
    with pytest.raises(ValueError, match="empty"):
        validate_image_bytes(b"", "empty.jpg")
    with pytest.raises(ValueError, match="Unsupported"):
        validate_image_bytes(b"abc", "malware.exe")
    with pytest.raises(ValueError, match="corrupted"):
        validate_image_bytes(b"not-a-real-image", "corrupt.jpg")

    # Flat uniform blank image should be rejected
    blank = np.full((64, 64, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", blank)
    assert ok
    with pytest.raises(ValueError, match="blank"):
        validate_image_bytes(buf.tobytes(), "blank.png")


# ==============================================================================
# 3. FastAPI Backend Integration Tests
# ==============================================================================

def test_root_and_health_endpoints():
    with TestClient(app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert r_root.json()["project_name"] == "Agri Nexa AI"

        r_health = client.get("/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "healthy"
        assert h["models"]["crop_health"]["is_loaded"] is True
        assert h["models"]["plant_disease"]["is_loaded"] is True


def test_analytics_and_care_guide_and_cors():
    with TestClient(app) as client:
        resp = client.get("/api/v1/analytics")
        assert resp.status_code == 200
        data = resp.json()
        assert "crop_health" in data and "plant_disease" in data
        assert data["plant_disease"]["num_classes"] == 16

        guide = client.get("/api/v1/care-guide", headers={"Origin": "https://agri-nexa-ai.vercel.app"})
        assert guide.status_code == 200
        assert guide.json()["total_conditions"] == 16
        assert guide.headers.get("access-control-allow-origin") == "https://agri-nexa-ai.vercel.app"


def test_crop_health_valid_and_invalid():
    with TestClient(app) as client:
        valid_payload = {
            "soil_moisture": 34.5,
            "ambient_temperature": 24.0,
            "soil_temperature": 20.0,
            "humidity": 60.0,
            "light_intensity": 650.0,
            "soil_ph": 6.5,
            "nitrogen_level": 36.0,
            "phosphorus_level": 32.0,
            "potassium_level": 34.0,
            "chlorophyll_content": 41.0,
            "electrochemical_signal": 1.2,
        }
        r_ok = client.post("/api/v1/crop-health", json=valid_payload)
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["health_status"] in {"Healthy", "Moderate Stress", "High Stress"}
        assert 0.0 <= body["vitality_score"] <= 100.0
        assert len(body["recommended_actions"]) >= 1

        # Negative moisture & pH > 14 -> 422
        bad_payload = valid_payload.copy()
        bad_payload["soil_moisture"] = -5.0
        bad_payload["soil_ph"] = 18.0
        r_bad = client.post("/api/v1/crop-health", json=bad_payload)
        assert r_bad.status_code == 422


def test_disease_detection_valid_gradcam_and_errors():
    test_manifest = pd.read_csv(PROJECT_ROOT / "datasets" / "processed" / "plant_disease" / "manifest_test.csv")
    real_img_path = PROJECT_ROOT / test_manifest.iloc[0]["filepath"]
    with open(real_img_path, "rb") as f:
        real_bytes = f.read()

    with TestClient(app) as client:
        r_ok = client.post(
            "/api/v1/disease-detection",
            files={"file": (real_img_path.name, real_bytes, "image/jpeg")},
            data={"generate_gradcam": "true"},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert len(body["top_3_predictions"]) == 3
        assert body["gradcam_base64"] is not None
        assert body["gradcam_base64"].startswith("data:image/png;base64,")

        # Corrupt upload -> 400
        r_corrupt = client.post(
            "/api/v1/disease-detection",
            files={"file": ("bad.jpg", b"corrupt_data", "image/jpeg")},
            data={"generate_gradcam": "false"},
        )
        assert r_corrupt.status_code == 400

        # Unsupported extension -> 400
        r_ext = client.post(
            "/api/v1/disease-detection",
            files={"file": ("doc.pdf", _make_textured_leaf_png_bytes(), "application/pdf")},
        )
        assert r_ext.status_code == 400


def test_service_unavailable_when_model_unloaded():
    with TestClient(app) as client:
        orig = registry.crop_health_predictor
        try:
            registry.crop_health_predictor = None
            r = client.post(
                "/api/v1/crop-health",
                json={
                    "soil_moisture": 30.0, "ambient_temperature": 22.0, "soil_temperature": 19.0,
                    "humidity": 55.0, "light_intensity": 500.0, "soil_ph": 6.5,
                    "nitrogen_level": 30.0, "phosphorus_level": 30.0, "potassium_level": 30.0,
                    "chlorophyll_content": 35.0, "electrochemical_signal": 1.0,
                },
            )
            assert r.status_code == 503
        finally:
            registry.crop_health_predictor = orig


# ==============================================================================
# 4. Frontend Assets, Charts & Offline Resilience Tests
# ==============================================================================

def test_frontend_theme_charts_and_offline_client():
    assert CSS_FILE.exists()
    assert PALETTE["forest_green"] == "#173D2B"

    # Confirm zero technical/mini-version copy in user-facing UI strings
    ui_files = [
        PROJECT_ROOT / "web" / "index.html",
        PROJECT_ROOT / "frontend" / "app.py",
        PROJECT_ROOT / "frontend" / "components" / "navbar.py",
        PROJECT_ROOT / "frontend" / "components" / "footer.py",
        *sorted((PROJECT_ROOT / "frontend" / "pages").glob("*.py")),
    ]
    for path in ui_files:
        lines = [
            ln for ln in path.read_text().splitlines()
            if not ln.strip().startswith(("import ", "from ", "#"))
        ]
        rendered_text = "\n".join(lines).lower()
        for banned in ["mini version", "uvicorn", "fastapi", "mobilenet", "random forest", "streamlit.io"]:
            assert banned not in rendered_text, f"Unexpected technical term '{banned}' in {path.name}"

    # Confirm Render & Vercel deployment artifacts exist
    for rel in ["render.yaml", ".python-version", "backend/requirements.txt", "web/vercel.json", "web/config.js", "web/app.js", "web/styles.css"]:
        assert (PROJECT_ROOT / rel).exists(), f"Missing deploy artifact: {rel}"

    web_html = (PROJECT_ROOT / "web" / "index.html").read_text()
    web_css = (PROJECT_ROOT / "web" / "styles.css").read_text()
    assert 'id="dashboard-menu-btn"' in web_html
    assert 'id="dashboard-drawer"' in web_html
    assert "hamburger-lines" in web_html
    assert web_html.count('step="any"') == 11
    assert "position: sticky" not in web_css
    assert "@media (max-width: 640px)" in web_css

    fig_bar = plot_probability_bars(
        [{"disease": "Healthy", "probability_percentage": 96.5}],
        "disease", "probability_percentage", "Confidence"
    )
    assert fig_bar is not None

    fig_gauge = plot_vitality_gauge(92.0, "Healthy")
    assert fig_gauge is not None

    fig_radar = plot_health_radar({
        "Soil Moisture (%)": {"percent_of_healthy": 98.0},
        "Nitrogen (mg/kg)": {"percent_of_healthy": 102.0},
        "Soil pH": {"percent_of_healthy": 100.0},
    })
    assert fig_radar is not None

    offline_client = AgriNexaAPIClient(base_url="http://127.0.0.1:59998")
    res = offline_client.check_health()
    assert res.success is False
    assert "Cannot connect" in (res.error or "")
