"""
Agri Nexa AI — Crop Health Assessment Page
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from frontend.api_client import client
from frontend.components.charts import plot_health_radar, plot_probability_bars, plot_vitality_gauge
from frontend.components.footer import render_footer
from frontend.components.navbar import render_navbar
from frontend.config import ASSETS_DIR, PALETTE

st.set_page_config(
    page_title="Crop Health AI • Agri Nexa AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

render_navbar(active_page="CropHealth")

st.markdown(
    """
    <div style="margin-bottom: 2rem;">
        <div class="nexa-section-tag">Soil &amp; Field Vitality</div>
        <h1 style="font-size: 2.5rem; font-weight: 800; color: #173D2B; margin-bottom: 0.4rem;">
            Crop Health Assessment
        </h1>
        <p style="font-size: 1.05rem; color: #6E7B72; max-width: 720px; line-height: 1.6;">
            Evaluate root-zone moisture, N-P-K macronutrients, soil pH, chlorophyll levels, and local microclimate
            to detect early physiological crop stress and prioritize corrective actions.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

presets_file = ASSETS_DIR / "samples" / "crop_health_presets.json"
DEFAULT_PRESETS = {
    "Healthy": {
        "soil_moisture": 35.0, "ambient_temperature": 24.0, "soil_temperature": 20.0,
        "humidity": 60.0, "light_intensity": 650.0, "soil_ph": 6.5,
        "nitrogen_level": 38.0, "phosphorus_level": 34.0, "potassium_level": 35.0,
        "chlorophyll_content": 42.0, "electrochemical_signal": 1.2,
    },
    "Moderate Stress": {
        "soil_moisture": 24.5, "ambient_temperature": 26.0, "soil_temperature": 21.5,
        "humidity": 54.0, "light_intensity": 520.0, "soil_ph": 6.2,
        "nitrogen_level": 24.0, "phosphorus_level": 25.0, "potassium_level": 22.0,
        "chlorophyll_content": 33.0, "electrochemical_signal": 1.1,
    },
    "High Stress": {
        "soil_moisture": 14.0, "ambient_temperature": 29.0, "soil_temperature": 23.0,
        "humidity": 46.0, "light_intensity": 420.0, "soil_ph": 5.6,
        "nitrogen_level": 11.5, "phosphorus_level": 19.0, "potassium_level": 18.0,
        "chlorophyll_content": 24.0, "electrochemical_signal": 0.8,
    },
}
if presets_file.exists():
    with open(presets_file) as f:
        PRESETS = json.load(f)
else:
    PRESETS = DEFAULT_PRESETS

if "health_inputs" not in st.session_state:
    st.session_state["health_inputs"] = PRESETS["Healthy"].copy()

st.markdown("#### ⚡ Load Sample Field Conditions")
p1, p2, p3 = st.columns(3)
with p1:
    if st.button("🌿 Healthy Field Plot", use_container_width=True):
        st.session_state["health_inputs"] = PRESETS["Healthy"].copy()
        st.session_state.pop("latest_health_result", None)
with p2:
    if st.button("⚠️ Moderate Stress Plot", use_container_width=True):
        st.session_state["health_inputs"] = PRESETS["Moderate Stress"].copy()
        st.session_state.pop("latest_health_result", None)
with p3:
    if st.button("🚨 High Stress Alert", use_container_width=True):
        st.session_state["health_inputs"] = PRESETS["High Stress"].copy()
        st.session_state.pop("latest_health_result", None)

vals = st.session_state["health_inputs"]

with st.form("crop_health_form"):
    st.markdown("##### 🌱 Soil Moisture, pH & Nutrients")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        soil_moisture = st.number_input("Soil Moisture (%)", 0.0, 100.0, float(vals["soil_moisture"]), step=0.5)
    with c2:
        nitrogen_level = st.number_input("Nitrogen N (mg/kg)", 0.0, 300.0, float(vals["nitrogen_level"]), step=1.0)
    with c3:
        phosphorus_level = st.number_input("Phosphorus P (mg/kg)", 0.0, 300.0, float(vals["phosphorus_level"]), step=1.0)
    with c4:
        potassium_level = st.number_input("Potassium K (mg/kg)", 0.0, 300.0, float(vals["potassium_level"]), step=1.0)
    with c5:
        soil_ph = st.number_input("Soil pH (0–14)", 0.0, 14.0, float(vals["soil_ph"]), step=0.1)

    st.markdown("##### ☀️ Environment & Leaf Vitality Indicators")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    with m1:
        ambient_temperature = st.number_input("Ambient Temp (°C)", -10.0, 60.0, float(vals["ambient_temperature"]), step=0.5)
    with m2:
        soil_temperature = st.number_input("Soil Temp (°C)", -10.0, 55.0, float(vals["soil_temperature"]), step=0.5)
    with m3:
        humidity = st.number_input("Humidity (%)", 0.0, 100.0, float(vals["humidity"]), step=1.0)
    with m4:
        light_intensity = st.number_input("Light (Lux)", 0.0, 2000.0, float(vals["light_intensity"]), step=10.0)
    with m5:
        chlorophyll_content = st.number_input("Chlorophyll (mg/m²)", 0.0, 100.0, float(vals["chlorophyll_content"]), step=0.5)
    with m6:
        electrochemical_signal = st.number_input("Foliar Signal (mV)", 0.0, 10.0, float(vals["electrochemical_signal"]), step=0.1)

    submitted = st.form_submit_button("🌿 Assess Crop Health Now", use_container_width=True)

if submitted:
    payload = {
        "soil_moisture": soil_moisture,
        "ambient_temperature": ambient_temperature,
        "soil_temperature": soil_temperature,
        "humidity": humidity,
        "light_intensity": light_intensity,
        "soil_ph": soil_ph,
        "nitrogen_level": nitrogen_level,
        "phosphorus_level": phosphorus_level,
        "potassium_level": potassium_level,
        "chlorophyll_content": chlorophyll_content,
        "electrochemical_signal": electrochemical_signal,
    }
    st.session_state["health_inputs"] = payload
    with st.spinner("⚙️ Evaluating soil and physiological crop health indicators..."):
        st.session_state["latest_health_result"] = client.predict_crop_health(payload)

if "latest_health_result" in st.session_state and st.session_state["latest_health_result"]:
    res = st.session_state["latest_health_result"]
    if not res.success:
        st.error(f"❌ {res.error}")
    else:
        data = res.data
        status = data["health_status"]
        conf = data["confidence_percentage"]
        vitality = data["vitality_score"]

        color_map = {"Healthy": "#2E7D32", "Moderate Stress": "#E65100", "High Stress": "#C62828"}
        accent = color_map.get(status, "#173D2B")

        st.markdown(
            f"""
            <div class="nexa-result-box" style="border-left: 6px solid {accent};">
                <div style="font-size: 0.82rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: {PALETTE['sage_green']};">
                    Crop Health Evaluation
                </div>
                <div style="display: flex; align-items: baseline; gap: 1.5rem; flex-wrap: wrap; margin-top: 0.65rem;">
                    <div class="nexa-metric-value" style="color: {accent};">{status}</div>
                    <div style="font-size: 1.25rem; font-weight: 700; color: {PALETTE['forest_green']};">
                        {conf:.1f}% Confidence &nbsp;|&nbsp; Vitality Score: {vitality:.0f}/100
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        v1, v2 = st.columns(2)
        with v1:
            st.plotly_chart(plot_vitality_gauge(vitality, status), use_container_width=True)
            st.plotly_chart(
                plot_probability_bars(
                    data["status_probabilities"], "status", "probability_percentage",
                    "Condition Likelihood"
                ),
                use_container_width=True,
            )
        with v2:
            st.plotly_chart(plot_health_radar(data["radar_comparison"]), use_container_width=True)

        d1, d2 = st.columns(2)
        with d1:
            st.markdown("#### 🔎 Identified Stress Drivers")
            for factor in data["stress_factors"]:
                st.info(f"• {factor}")
        with d2:
            st.markdown("#### 🛠️ Recommended Field Actions")
            for act in data["recommended_actions"]:
                st.success(f"✓ {act}")

        st.caption(f"ℹ️ {data.get('advisory_disclaimer')}")

render_footer()
