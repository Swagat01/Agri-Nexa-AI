"""
Agri Nexa AI — Resilient FastAPI Client
=======================================
Centralizes all HTTP communication between Streamlit UI and FastAPI backend
with strict timeouts, graceful offline handling, and typed responses.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

import requests

from frontend.config import BACKEND_URL


@dataclass
class APIResponse:
    success: bool
    status_code: int
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class AgriNexaAPIClient:
    def __init__(self, base_url: str = BACKEND_URL, timeout: int = 20):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, endpoint: str, **kwargs) -> APIResponse:
        url = f"{self.base_url}{endpoint}"
        kwargs.setdefault("timeout", self.timeout)
        try:
            resp = requests.request(method, url, **kwargs)
            if 200 <= resp.status_code < 300:
                return APIResponse(success=True, status_code=resp.status_code, data=resp.json())
            try:
                err_json = resp.json()
                detail = err_json.get("detail") or err_json.get("error") or resp.text
            except Exception:
                detail = resp.text or f"HTTP Error {resp.status_code}"
            return APIResponse(success=False, status_code=resp.status_code, error=str(detail))
        except requests.exceptions.ConnectionError:
            return APIResponse(
                success=False,
                status_code=0,
                error=f"Cannot connect to Agri Nexa AI backend at {self.base_url}. Verify FastAPI is running.",
            )
        except requests.exceptions.Timeout:
            return APIResponse(
                success=False,
                status_code=408,
                error="Request timed out while waiting for AI inference.",
            )
        except Exception as exc:
            return APIResponse(success=False, status_code=500, error=f"Unexpected client error: {exc}")

    def check_health(self) -> APIResponse:
        return self._request("GET", "/health", timeout=4)

    def get_analytics(self) -> APIResponse:
        return self._request("GET", "/api/v1/analytics", timeout=5)

    def predict_crop_health(self, payload: Dict[str, float]) -> APIResponse:
        return self._request("POST", "/api/v1/crop-health", json=payload, timeout=15)

    def detect_disease(self, image_bytes: bytes, filename: str, generate_gradcam: bool = True) -> APIResponse:
        files = {"file": (filename, image_bytes, "image/jpeg")}
        data = {"generate_gradcam": "true" if generate_gradcam else "false"}
        return self._request("POST", "/api/v1/disease-detection", files=files, data=data, timeout=30)


client = AgriNexaAPIClient()
