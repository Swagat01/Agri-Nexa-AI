/**
 * Agri Nexa AI — Deployment API Endpoint Configuration
 *
 * 1. Local development automatically uses http://127.0.0.1:8000
 * 2. After deploying backend/ on Render, replace RENDER_BACKEND_URL below
 *    with your live Render URL (e.g. "https://agri-nexa-ai-backend.onrender.com").
 */
window.AGRI_NEXA_CONFIG = {
  RENDER_BACKEND_URL: "https://agri-nexa-ai-backend.onrender.com",
  getApiBaseUrl: function () {
    const params = new URLSearchParams(window.location.search);
    const paramApi = params.get("api");
    if (paramApi) {
      const cleaned = paramApi.replace(/\/+$/, "");
      localStorage.setItem("agrinexa_api_url", cleaned);
      return cleaned;
    }
    const stored = localStorage.getItem("agrinexa_api_url");
    if (stored) return stored;

    const host = window.location.hostname;
    if (host === "localhost" || host === "127.0.0.1" || host === "") {
      return "http://127.0.0.1:8000";
    }
    return this.RENDER_BACKEND_URL.replace(/\/+$/, "");
  }
};
