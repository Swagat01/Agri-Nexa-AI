/**
 * Agri Nexa AI — Production Web Application Logic
 */

const API_BASE = window.AGRI_NEXA_CONFIG.getApiBaseUrl();

let selectedLeafBlob = null;
let selectedLeafName = "leaf_sample.jpg";
let cropHealthPresets = null;
let careGuideData = [];
let guideFilterMode = "All";

// Fallback presets in case sample JSON hasn't finished loading
const FALLBACK_HEALTH_PRESETS = {
  Healthy: {
    soil_moisture: 35.0, ambient_temperature: 24.0, soil_temperature: 20.0,
    humidity: 60.0, light_intensity: 650.0, soil_ph: 6.5,
    nitrogen_level: 38.0, phosphorus_level: 34.0, potassium_level: 35.0,
    chlorophyll_content: 42.0, electrochemical_signal: 1.2
  },
  "Moderate Stress": {
    soil_moisture: 24.5, ambient_temperature: 26.0, soil_temperature: 21.5,
    humidity: 54.0, light_intensity: 520.0, soil_ph: 6.2,
    nitrogen_level: 24.0, phosphorus_level: 25.0, potassium_level: 22.0,
    chlorophyll_content: 33.0, electrochemical_signal: 1.1
  },
  "High Stress": {
    soil_moisture: 14.0, ambient_temperature: 29.0, soil_temperature: 23.0,
    humidity: 46.0, light_intensity: 420.0, soil_ph: 5.6,
    nitrogen_level: 11.5, phosphorus_level: 19.0, potassium_level: 18.0,
    chlorophyll_content: 24.0, electrochemical_signal: 0.8
  }
};

const TAB_LABELS = {
  home: "Overview",
  disease: "Leaf Disease AI",
  health: "Crop Health AI",
  guide: "Crop Care Guide"
};

function toggleDashboardMenu(forceOpen) {
  const drawer = document.getElementById("dashboard-drawer");
  const btn = document.getElementById("dashboard-menu-btn");
  if (!drawer || !btn) return;
  const shouldOpen = typeof forceOpen === "boolean" ? forceOpen : drawer.hasAttribute("hidden");
  if (shouldOpen) {
    drawer.removeAttribute("hidden");
    btn.classList.add("is-open");
    btn.setAttribute("aria-expanded", "true");
  } else {
    drawer.setAttribute("hidden", "");
    btn.classList.remove("is-open");
    btn.setAttribute("aria-expanded", "false");
  }
}

// Navigation
function navigateTo(tabId) {
  document.querySelectorAll(".view").forEach(el => el.classList.remove("active"));
  document.querySelectorAll(".nav-btn").forEach(el => {
    el.classList.toggle("active", el.dataset.tab === tabId);
  });
  const target = document.getElementById(`view-${tabId}`);
  if (target) target.classList.add("active");
  const chip = document.getElementById("current-page-chip");
  if (chip && TAB_LABELS[tabId]) chip.textContent = TAB_LABELS[tabId];
  toggleDashboardMenu(false);
  window.scrollTo({ top: 0, behavior: "smooth" });
  if (tabId === "guide" && careGuideData.length === 0) {
    loadCareGuide();
  }
  if (tabId === "health" && window.Plotly) {
    resizeHealthCharts();
  }
}

// Quiet status ping with Render cold-start tolerance (never exposes technical/backend strings)
async function checkServiceAvailability() {
  const pill = document.getElementById("status-pill");
  const txt = document.getElementById("status-text");
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5000);
    const resp = await fetch(`${API_BASE}/health`, { signal: controller.signal });
    clearTimeout(timer);
    if (resp.ok) {
      pill.classList.remove("waking");
      txt.textContent = "Ready";
      return true;
    }
  } catch (e) {
    // Cloud instance may be waking up silently
  }
  pill.classList.add("waking");
  txt.textContent = "Waking...";
  return false;
}

// Safe fetch wrapper with cold-start retry hint
async function callAI(endpoint, options, loaderTextEl) {
  const slowTimer = setTimeout(() => {
    if (loaderTextEl) {
      loaderTextEl.textContent = "Waking up AI diagnostic server (initial cloud startup can take ~30s)...";
    }
  }, 4500);

  try {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 60000);
    const resp = await fetch(`${API_BASE}${endpoint}`, { ...options, signal: controller.signal });
    clearTimeout(timeoutId);
    clearTimeout(slowTimer);

    const payload = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(payload.detail || payload.error || "Unable to complete analysis. Please verify your inputs.");
    }
    document.getElementById("status-pill").classList.remove("waking");
    document.getElementById("status-text").textContent = "Ready";
    return payload;
  } catch (err) {
    clearTimeout(slowTimer);
    if (err.name === "AbortError") {
      throw new Error("The request took too long. Please click analyze once more in a few seconds.");
    }
    throw err;
  }
}

// ======================= LEAF DISEASE LOGIC =======================
function setupUploadHandlers() {
  const fileInput = document.getElementById("leaf-file-input");
  const dropzone = document.getElementById("dropzone");

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      setLeafFile(e.target.files[0], e.target.files[0].name);
    }
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setLeafFile(e.dataTransfer.files[0], e.dataTransfer.files[0].name);
    }
  });
}

function setLeafFile(blob, name) {
  selectedLeafBlob = blob;
  selectedLeafName = name;
  const reader = new FileReader();
  reader.onload = (ev) => {
    document.getElementById("thumb-preview").src = ev.target.result;
    document.getElementById("res-orig-img").src = ev.target.result;
  };
  reader.readAsDataURL(blob);

  document.getElementById("selected-filename").textContent = name;
  document.getElementById("preview-bar").style.display = "flex";
  document.getElementById("disease-error").style.display = "none";
}

async function loadSampleLeaf(relPath, displayName) {
  try {
    const resp = await fetch(relPath);
    if (!resp.ok) throw new Error("Sample image unavailable.");
    const blob = await resp.blob();
    setLeafFile(blob, displayName);
  } catch (err) {
    showError("disease-error", err.message);
  }
}

async function analyzeLeaf() {
  if (!selectedLeafBlob) return;
  const loader = document.getElementById("disease-loader");
  const loaderTxt = document.getElementById("disease-loader-text");
  const errBox = document.getElementById("disease-error");
  const btn = document.getElementById("analyze-leaf-btn");

  errBox.style.display = "none";
  loaderTxt.textContent = "Analyzing leaf patterns & generating lesion focus map...";
  loader.classList.add("active");
  btn.disabled = true;

  try {
    const fd = new FormData();
    fd.append("file", selectedLeafBlob, selectedLeafName);
    const wantHeatmap = document.getElementById("gradcam-toggle").checked;
    fd.append("generate_gradcam", wantHeatmap ? "true" : "false");

    const data = await callAI("/api/v1/disease-detection", { method: "POST", body: fd }, loaderTxt);
    renderDiseaseResults(data);
    saveScanToHistory(data);
  } catch (err) {
    showError("disease-error", err.message);
  } finally {
    loader.classList.remove("active");
    btn.disabled = false;
  }
}

function renderDiseaseResults(data) {
  const resultsEl = document.getElementById("disease-results");
  const banner = document.getElementById("disease-banner");
  const badge = document.getElementById("disease-badge");
  const isHealthy = (data.condition || "").toLowerCase() === "healthy";

  banner.classList.toggle("diseased", !isHealthy);
  badge.textContent = isHealthy ? "Healthy Foliage" : "Condition Detected";
  badge.className = `badge ${isHealthy ? "badge-healthy" : "badge-diseased"}`;

  document.getElementById("disease-title").textContent = `${data.crop}: ${data.disease_name}`;
  document.getElementById("disease-conf").textContent = `${data.confidence_percentage.toFixed(1)}% Confidence`;
  document.getElementById("disease-pathogen").innerHTML = `<strong>Crop:</strong> ${data.crop} &nbsp;&bull;&nbsp; <strong>Causal Agent:</strong> <em>${data.pathogen}</em>`;

  const lowConf = document.getElementById("disease-low-conf");
  if (data.low_confidence_warning) {
    lowConf.textContent = data.low_confidence_warning;
    lowConf.style.display = "block";
  } else {
    lowConf.style.display = "none";
  }

  const gradImg = document.getElementById("res-gradcam-img");
  const gradCap = document.getElementById("gradcam-caption");
  if (data.gradcam_base64) {
    gradImg.src = data.gradcam_base64;
    gradImg.style.display = "inline-block";
    gradCap.textContent = "Warm red/yellow highlights show foliar areas that contributed most to this finding.";
  } else {
    gradImg.style.display = "none";
    gradCap.textContent = "Visual lesion focus overlay was not requested for this scan.";
  }

  // Render Top-3 bars cleanly
  const barsWrap = document.getElementById("disease-prob-bars");
  barsWrap.innerHTML = "";
  (data.top_3_predictions || []).forEach((item, idx) => {
    const row = document.createElement("div");
    row.style.marginBottom = "0.75rem";
    const pct = Math.max(0, Math.min(100, item.probability_percentage));
    const barCol = idx === 0 ? "var(--forest)" : "var(--sage)";
    row.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:baseline; gap:0.5rem; flex-wrap:wrap; font-size:0.88rem; font-weight:600; margin-bottom:0.25rem;">
        <span>${item.crop} — ${item.disease}</span>
        <span>${pct.toFixed(1)}%</span>
      </div>
      <div style="height:10px; border-radius:999px; background:#EDF1EB; overflow:hidden;">
        <div style="width:${pct}%; height:100%; background:${barCol}; border-radius:999px;"></div>
      </div>
    `;
    barsWrap.appendChild(row);
  });

  document.getElementById("res-symptoms").textContent = data.symptoms || "";
  document.getElementById("res-prevention").textContent = data.preventive_guidance || "";
  document.getElementById("disease-disclaimer").textContent = data.diagnostic_disclaimer || "";
  resultsEl.style.display = "block";
}

// Local Scan History
function saveScanToHistory(data) {
  try {
    const list = JSON.parse(localStorage.getItem("agrinexa_scan_history") || "[]");
    list.unshift({
      crop: data.crop,
      disease: data.disease_name,
      condition: data.condition,
      confidence: data.confidence_percentage,
      time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
    });
    localStorage.setItem("agrinexa_scan_history", JSON.stringify(list.slice(0, 6)));
    renderScanHistory();
  } catch (e) {}
}

function renderScanHistory() {
  const wrap = document.getElementById("scan-history-wrap");
  const listEl = document.getElementById("scan-history-list");
  try {
    const list = JSON.parse(localStorage.getItem("agrinexa_scan_history") || "[]");
    if (!list.length) {
      wrap.style.display = "none";
      return;
    }
    wrap.style.display = "block";
    listEl.innerHTML = list.map(item => `
      <div class="history-item">
        <strong>${item.crop}: ${item.disease}</strong> (${item.confidence.toFixed(1)}%) &middot; <span style="color:var(--muted)">${item.time}</span>
      </div>
    `).join("");
  } catch (e) {
    wrap.style.display = "none";
  }
}

function clearScanHistory() {
  localStorage.removeItem("agrinexa_scan_history");
  renderScanHistory();
}

// ======================= CROP HEALTH LOGIC =======================
async function loadHealthPresets() {
  try {
    const r = await fetch("samples/crop_health_presets.json");
    if (r.ok) cropHealthPresets = await r.json();
  } catch (e) {}
  if (!cropHealthPresets) cropHealthPresets = FALLBACK_HEALTH_PRESETS;
  applyHealthPreset("Healthy");
}

function applyHealthPreset(key) {
  const data = (cropHealthPresets && cropHealthPresets[key]) || FALLBACK_HEALTH_PRESETS[key];
  if (!data) return;
  Object.entries(data).forEach(([k, v]) => {
    const input = document.getElementById(`f-${k}`);
    if (input) input.value = v;
  });
}

async function submitCropHealth(e) {
  e.preventDefault();
  const keys = [
    "soil_moisture", "ambient_temperature", "soil_temperature", "humidity",
    "light_intensity", "soil_ph", "nitrogen_level", "phosphorus_level",
    "potassium_level", "chlorophyll_content", "electrochemical_signal"
  ];
  const payload = {};
  keys.forEach(k => {
    payload[k] = parseFloat(document.getElementById(`f-${k}`).value);
  });

  const loader = document.getElementById("health-loader");
  const loaderTxt = document.getElementById("health-loader-text");
  const errBox = document.getElementById("health-error");
  errBox.style.display = "none";
  loaderTxt.textContent = "Evaluating soil and physiological crop health indicators...";
  loader.classList.add("active");

  try {
    const data = await callAI("/api/v1/crop-health", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    }, loaderTxt);
    renderHealthResults(data);
  } catch (err) {
    showError("health-error", err.message);
  } finally {
    loader.classList.remove("active");
  }
}

function renderHealthResults(data) {
  document.getElementById("health-results").style.display = "block";
  const banner = document.getElementById("health-banner");
  const st = data.health_status || "Healthy";

  banner.classList.remove("diseased", "moderate");
  if (st.includes("High")) banner.classList.add("diseased");
  else if (st.includes("Moderate")) banner.classList.add("moderate");

  document.getElementById("health-status-val").textContent = st;
  document.getElementById("health-conf-val").textContent = `${data.confidence_percentage.toFixed(1)}% Confidence  |  Vitality Score: ${data.vitality_score.toFixed(0)}/100`;

  const sList = document.getElementById("stress-factors-list");
  sList.innerHTML = (data.stress_factors || []).map(x => `<li>${x}</li>`).join("");

  const aList = document.getElementById("care-actions-list");
  aList.innerHTML = (data.recommended_actions || []).map(x => `<li>${x}</li>`).join("");

  document.getElementById("health-disclaimer").textContent = data.advisory_disclaimer || "";

  if (window.Plotly) {
    const isNarrow = window.innerWidth <= 640;
    const gColor = st === "Healthy" ? "#2E7D32" : (st.includes("Moderate") ? "#E65100" : "#C62828");
    Plotly.newPlot("vitality-gauge-plot", [{
      type: "indicator",
      mode: "gauge+number",
      value: data.vitality_score,
      number: { suffix: "%", font: { size: isNarrow ? 26 : 32, color: "#173D2B" } },
      title: { text: `Crop Vitality Index (${st})`, font: { size: isNarrow ? 13 : 15, color: "#202722" } },
      gauge: {
        axis: {
          range: [0, 100],
          tickvals: [0, 25, 50, 75, 100],
          tickfont: { size: isNarrow ? 10 : 12 }
        },
        bar: { color: gColor },
        bgcolor: "#F0F2ED",
        steps: [
          { range: [0, 40], color: "rgba(198,40,40,0.14)" },
          { range: [40, 75], color: "rgba(230,81,0,0.14)" },
          { range: [75, 100], color: "rgba(46,125,50,0.16)" }
        ]
      }
    }], {
      margin: { l: isNarrow ? 34 : 26, r: isNarrow ? 34 : 26, t: isNarrow ? 46 : 50, b: 14 },
      paper_bgcolor: "rgba(0,0,0,0)"
    }, { responsive: true, displayModeBar: false });

    const radar = data.radar_comparison || {};
    const rawLabels = Object.keys(radar);
    const shortMap = {
      "Soil Moisture (%)": "Moisture",
      "Nitrogen (mg/kg)": "Nitrogen",
      "Phosphorus (mg/kg)": "Phosphorus",
      "Potassium (mg/kg)": "Potassium",
      "Chlorophyll (mg/m2)": "Chlorophyll",
      "Chlorophyll (mg/m²)": "Chlorophyll",
      "Soil pH": "Soil pH"
    };
    const labels = isNarrow ? rawLabels.map(k => shortMap[k] || k.replace(/\s*\([^)]*\)/, "")) : rawLabels;
    const pcts = rawLabels.map(k => Math.min(160, radar[k].percent_of_healthy));
    const base = rawLabels.map(() => 100);

    Plotly.newPlot("health-radar-plot", [
      {
        type: "scatterpolar",
        r: [...base, base[0]],
        theta: [...labels, labels[0]],
        fill: "toself",
        fillcolor: "rgba(125,155,121,0.16)",
        line: { color: "#7D9B79", dash: "dash" },
        name: "Healthy Target"
      },
      {
        type: "scatterpolar",
        r: [...pcts, pcts[0]],
        theta: [...labels, labels[0]],
        fill: "toself",
        fillcolor: "rgba(23,61,43,0.24)",
        line: { color: "#173D2B", width: 2.5 },
        name: "Field Reading"
      }
    ], {
      title: { text: "Field Balance vs. Healthy Target", font: { size: isNarrow ? 13 : 15, color: "#173D2B" } },
      polar: {
        radialaxis: {
          visible: true,
          range: [0, 160],
          dtick: isNarrow ? 50 : 40,
          ticksuffix: "%",
          tickfont: { size: isNarrow ? 9 : 11 }
        },
        angularaxis: { tickfont: { size: isNarrow ? 10 : 11 } }
      },
      legend: { orientation: "h", y: isNarrow ? -0.22 : -0.2, font: { size: isNarrow ? 10 : 11 } },
      margin: { l: isNarrow ? 56 : 50, r: isNarrow ? 56 : 50, t: isNarrow ? 44 : 50, b: isNarrow ? 52 : 45 },
      paper_bgcolor: "rgba(0,0,0,0)"
    }, { responsive: true, displayModeBar: false });
  }
}

function resizeHealthCharts() {
  if (!window.Plotly) return;
  ["vitality-gauge-plot", "health-radar-plot"].forEach(id => {
    const el = document.getElementById(id);
    if (el && el.data) {
      Plotly.Plots.resize(el);
    }
  });
}

// ======================= CROP CARE GUIDE =======================
async function loadCareGuide() {
  try {
    const r = await fetch(`${API_BASE}/api/v1/care-guide`);
    if (r.ok) {
      const json = await r.json();
      careGuideData = json.conditions || [];
    }
  } catch (e) {}
  renderCareGuide();
}

function setGuideFilter(mode) {
  guideFilterMode = mode;
  document.querySelectorAll(".filter-btn").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.filter === mode);
  });
  renderCareGuide();
}

function renderCareGuide() {
  const wrap = document.getElementById("guide-cards");
  const q = (document.getElementById("guide-search").value || "").toLowerCase();

  if (!careGuideData.length) {
    wrap.innerHTML = `<div class="card"><p>Connect to the Agri Nexa AI service to browse live pathogen &amp; crop care cards.</p></div>`;
    return;
  }

  const filtered = careGuideData.filter(item => {
    if (guideFilterMode !== "All" && item.condition !== guideFilterMode) return false;
    const hay = `${item.crop} ${item.disease} ${item.pathogen} ${item.symptoms}`.toLowerCase();
    return hay.includes(q);
  });

  if (!filtered.length) {
    wrap.innerHTML = `<div class="card"><p>No matching crop conditions found for your search filter.</p></div>`;
    return;
  }

  wrap.innerHTML = filtered.map(item => {
    const isH = item.condition === "Healthy";
    return `
      <div class="card">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.55rem;">
          <h3 style="margin:0;">${item.crop}: ${item.disease}</h3>
          <span class="badge ${isH ? "badge-healthy" : "badge-diseased"}">${item.condition}</span>
        </div>
        <div style="font-size:0.84rem; color:var(--sage); font-weight:600; margin-bottom:0.65rem;">Causal Agent: ${item.pathogen}</div>
        <p style="margin-bottom:0.5rem;"><strong>Symptoms:</strong> ${item.symptoms}</p>
        <p><strong>Care &amp; Prevention:</strong> ${item.prevention}</p>
      </div>
    `;
  }).join("");
}

function showError(boxId, message) {
  const box = document.getElementById(boxId);
  box.textContent = message;
  box.style.display = "block";
}

// Init
document.addEventListener("DOMContentLoaded", () => {
  setupUploadHandlers();
  loadHealthPresets();
  renderScanHistory();
  checkServiceAvailability();
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") toggleDashboardMenu(false);
  });
  window.addEventListener("resize", () => {
    resizeHealthCharts();
  });
});
