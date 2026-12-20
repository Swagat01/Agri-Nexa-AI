# 🚀 Deploying Agri Nexa AI on Render (Backend) & Vercel (Frontend)

This guide explains how to deploy **Agri Nexa AI** cleanly into production using **Render** for the Python AI API backend and **Vercel** for the Apple-inspired web frontend.

---

## Step 1: Push Project to GitHub

Your repository already includes a `.gitignore` that excludes `venv/` and the large `datasets/` folder while keeping your trained `models/` (`13 MB` total), `backend/`, `src/`, `web/`, `render.yaml`, and `.python-version`.

```bash
cd /Users/swagatratha/.gemini/antigravity/scratch/Agri-Nexa-AI
git init
git add .
git commit -m "feat: deploy-ready Agri Nexa AI platform for Render and Vercel"
# Add your GitHub repo remote and push:
# git remote add origin https://github.com/<your-username>/Agri-Nexa-AI.git
# git branch -M main && git push -u origin main
```

---

## Step 2: Deploy Backend on Render

1. Log in to **[render.com](https://render.com)** and click **New + → Web Service** (or **Blueprint** using `render.yaml`).
2. Connect your GitHub repository `Agri-Nexa-AI`.
3. Configure these settings (auto-populated if using `render.yaml`):
   * **Runtime**: Python 3 (`3.11.5` via `.python-version`)
   * **Build Command**: `pip install --upgrade pip && pip install -r backend/requirements.txt`
   * **Start Command**: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
   * **Health Check Path**: `/health`
   * **Environment Variables**:
     * `PYTHON_VERSION` = `3.11.5`
     * `TF_CPP_MIN_LOG_LEVEL` = `2`
     * `ALLOWED_ORIGIN_REGEX` = `https://.*\.vercel\.app`
4. Click **Create Web Service** and wait for the build to go Live.
5. Copy your live Render URL (e.g., `https://agri-nexa-ai-backend.onrender.com`).

> **Note on Render Free Tier RAM**: `backend/requirements.txt` uses `tensorflow-cpu==2.22.0` (avoiding heavy Nvidia CUDA dependencies). Keep single worker (`uvicorn` default) so memory stays minimal. If TensorFlow + models exceed Render's 512 MB Free plan during image inference spikes, upgrade to Render **Starter (2 GB RAM)** or keep `TF_CPP_MIN_LOG_LEVEL=2`.

---

## Step 3: Deploy Frontend on Vercel

1. Open `web/config.js` and update `RENDER_BACKEND_URL` with your actual Render URL from Step 2:
   ```javascript
   RENDER_BACKEND_URL: "https://your-actual-service.onrender.com",
   ```
   Commit and push that change to GitHub (`git commit -am "chore: set live Render backend URL" && git push`).
2. Log in to **[vercel.com](https://vercel.com)** → **Add New Project** → Import `Agri-Nexa-AI`.
3. Set **Root Directory** to `web`.
   * **Framework Preset**: `Other` (Static HTML/CSS/JS)
   * **Build Command**: *(leave empty)*
   * **Output Directory**: `.` *(or leave default)*
4. Click **Deploy**! Within ~15 seconds your **Agri Nexa AI** frontend is live globally on `https://<your-project>.vercel.app`.

> **Tip**: You can also test any Render URL dynamically on Vercel without rebuilding by visiting `https://your-app.vercel.app/?api=https://your-backend.onrender.com`.
