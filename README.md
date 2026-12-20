# 🌱 Agri Nexa AI — Plant Disease Detection & Crop Health Platform

**Agri Nexa AI** is an AI-powered precision agriculture platform combining **Visual Leaf Disease Detection** (with Grad-CAM Lesion Focus Heatmaps) and **Root-Zone Crop Health Assessment**, engineered with a decoupled Render-ready FastAPI backend and a Vercel-ready Apple-inspired web frontend.

---

## 🚀 Deploy Ready Architecture

* **Frontend (`web/`) → Vercel**: Clean, responsive Apple-inspired web application (Zero build errors, drag-and-drop leaf scanner, interactive Plotly vitality gauges & radar charts, searchable Crop Care Guide, printable care reports, and browser scan history).
* **Backend (`backend/`) → Render**: FastAPI REST service (`uvicorn`), CPU-optimized `backend/requirements.txt` (`tensorflow-cpu==2.22.0`), `render.yaml` blueprint, and Vercel CORS regex configuration.
* **Local UI Alternative (`frontend/`)**: Streamlined Streamlit web interface for local demonstrations.

See **[DEPLOY_RENDER_VERCEL.md](documentation/DEPLOY_RENDER_VERCEL.md)** for step-by-step cloud deployment instructions.

---

## 💻 Local Run Instructions

### 1. Start the AI API Server (Terminal 1)
```bash
cd /Users/swagatratha/.gemini/antigravity/scratch/Agri-Nexa-AI
source venv/bin/activate
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Start the Vercel Web Frontend Locally (Terminal 2)
```bash
cd /Users/swagatratha/.gemini/antigravity/scratch/Agri-Nexa-AI/web
python3 -m http.server 3000
```
Open **[http://localhost:3000](http://localhost:3000)** in your browser (or launch Streamlit via `streamlit run frontend/app.py` at **[http://localhost:8501](http://localhost:8501)**).

---

## 🧪 Automated Testing
```bash
cd /Users/swagatratha/.gemini/antigravity/scratch/Agri-Nexa-AI
source venv/bin/activate
PYTHONPATH=. pytest tests/ -v
```
