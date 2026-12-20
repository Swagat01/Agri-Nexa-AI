"""
Agri Nexa AI — Plant Disease Detection Page
"""

import base64
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from frontend.api_client import client
from frontend.components.charts import plot_probability_bars
from frontend.components.footer import render_footer
from frontend.components.navbar import render_navbar
from frontend.config import ASSETS_DIR, PALETTE

st.set_page_config(
    page_title="Leaf Disease AI • Agri Nexa AI",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="collapsed",
)

render_navbar(active_page="Disease")

st.markdown(
    """
    <div style="margin-bottom: 2rem;">
        <div class="nexa-section-tag">Visual Plant Pathology</div>
        <h1 style="font-size: 2.5rem; font-weight: 800; color: #173D2B; margin-bottom: 0.4rem;">
            Leaf Disease Detection
        </h1>
        <p style="font-size: 1.05rem; color: #6E7B72; max-width: 720px; line-height: 1.6;">
            Upload a clear leaf photograph to detect healthy foliage or foliar infections across 16 crop classes,
            with highlighted lesion focus maps and preventive agronomic care steps.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

samples_dir = ASSETS_DIR / "samples"
sample_buttons = [
    ("apple_scab.jpg", "🍎 Apple Scab"),
    ("apple_healthy.jpg", "🍏 Healthy Apple"),
    ("corn_rust.jpg", "🌽 Corn Rust"),
    ("potato_blight.jpg", "🥔 Potato Late Blight"),
    ("tomato_healthy.jpg", "🍅 Healthy Tomato"),
]
st.markdown("#### ⚡ Try Instant Sample Leaves")
s_cols = st.columns(len(sample_buttons))
for i, (fname, label) in enumerate(sample_buttons):
    s_path = samples_dir / fname
    if s_path.exists():
        with s_cols[i]:
            if st.button(label, key=f"sample_leaf_{i}", use_container_width=True):
                with open(s_path, "rb") as f:
                    st.session_state["active_leaf_bytes"] = f.read()
                st.session_state["active_leaf_name"] = fname
                st.session_state.pop("latest_disease_result", None)

uploaded = st.file_uploader(
    "Upload a leaf photograph (JPG, JPEG, PNG, or WEBP — max 10 MB)",
    type=["jpg", "jpeg", "png", "webp"],
    help="Capture a close-up image focusing on a single leaf for clearer lesion inspection.",
)

img_bytes = None
img_name = "leaf_sample.jpg"

if uploaded is not None:
    img_bytes = uploaded.getvalue()
    img_name = uploaded.name
    st.session_state["active_leaf_bytes"] = img_bytes
    st.session_state["active_leaf_name"] = img_name
elif "active_leaf_bytes" in st.session_state:
    img_bytes = st.session_state["active_leaf_bytes"]
    img_name = st.session_state.get("active_leaf_name", "leaf_sample.jpg")

c_opt, c_btn = st.columns([3, 1])
with c_opt:
    enable_focus_map = st.checkbox("Show AI Visual Lesion Focus Map", value=True)
with c_btn:
    analyze = st.button("🔬 Analyze Leaf Health", use_container_width=True, disabled=(img_bytes is None))

if img_bytes and not analyze and "latest_disease_result" not in st.session_state:
    st.image(img_bytes, caption=f"Selected Leaf: {img_name}", width=340)

if analyze and img_bytes:
    with st.spinner("🧠 Analyzing leaf patterns and lesion spots..."):
        api_res = client.detect_disease(img_bytes, img_name, generate_gradcam=enable_focus_map)
    st.session_state["latest_disease_result"] = api_res
    st.session_state["latest_disease_image"] = img_bytes
    if api_res.success and api_res.data:
        hist = st.session_state.setdefault("scan_history", [])
        hist.insert(0, {
            "crop": api_res.data["crop"],
            "disease": api_res.data["disease_name"],
            "confidence": api_res.data["confidence_percentage"],
        })
        st.session_state["scan_history"] = hist[:5]

if "latest_disease_result" in st.session_state and st.session_state["latest_disease_result"]:
    res = st.session_state["latest_disease_result"]
    if not res.success:
        st.error(f"❌ {res.error}")
    else:
        data = res.data
        crop = data["crop"]
        disease = data["disease_name"]
        condition = data["condition"]
        pathogen = data.get("pathogen", "N/A")
        conf = data["confidence_percentage"]
        heatmap_b64 = data.get("gradcam_base64")
        top3 = data.get("top_3_predictions", [])
        warning = data.get("low_confidence_warning")

        is_healthy = condition.lower() == "healthy"
        badge_bg = "rgba(46, 125, 50, 0.16)" if is_healthy else "rgba(198, 40, 40, 0.15)"
        badge_col = "#1B5E20" if is_healthy else "#B71C1C"
        border_col = "#2E7D32" if is_healthy else "#C62828"

        st.markdown(
            f"""
            <div class="nexa-result-box" style="border-left: 6px solid {border_col};">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                    <span style="font-size: 0.82rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: {PALETTE['sage_green']};">
                        Diagnostic Summary
                    </span>
                    <span style="padding: 0.35rem 0.9rem; border-radius: 9999px; background: {badge_bg}; color: {badge_col}; font-weight: 700; font-size: 0.82rem;">
                        {'HEALTHY FOLIAGE' if is_healthy else 'CONDITION DETECTED'}
                    </span>
                </div>
                <div style="display: flex; align-items: baseline; gap: 1.5rem; flex-wrap: wrap; margin-top: 0.7rem;">
                    <div class="nexa-metric-value">{crop}: {disease}</div>
                    <div style="font-size: 1.3rem; font-weight: 700; color: {PALETTE['forest_green']};">
                        {conf:.1f}% Confidence
                    </div>
                </div>
                <div style="font-size: 0.95rem; color: {PALETTE['muted_grey']}; margin-top: 0.45rem;">
                    <strong>Crop:</strong> {crop} &nbsp;&bull;&nbsp; <strong>Causal Agent:</strong> <em>{pathogen}</em>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if warning:
            st.warning(warning)

        st.markdown("### 🖼️ Leaf Comparison & Lesion Focus Map")
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("##### Original Leaf Photograph")
            st.image(st.session_state["latest_disease_image"], use_container_width=True)
        with c_right:
            st.markdown("##### Visual Lesion Focus Map")
            if heatmap_b64 and heatmap_b64.startswith("data:image/png;base64,"):
                raw_png = base64.b64decode(heatmap_b64.split(",", 1)[1])
                st.image(raw_png, use_container_width=True)
                st.caption("Warm red/yellow highlights show foliar areas that influenced this result.")
            else:
                st.info("Visual focus overlay was not requested for this scan.")

        col_chart, col_info = st.columns([3, 2])
        with col_chart:
            if top3:
                fig = plot_probability_bars(top3, "disease", "probability_percentage", "Top 3 Likely Conditions")
                st.plotly_chart(fig, use_container_width=True)
        with col_info:
            st.markdown("#### 🔬 Symptoms & Field Care")
            with st.expander("🍂 Characteristic Symptoms", expanded=True):
                st.write(data.get("symptoms"))
            with st.expander("🛡️ Recommended Preventive Care", expanded=True):
                st.write(data.get("preventive_guidance"))

        st.caption(f"ℹ️ {data.get('diagnostic_disclaimer')}")

if st.session_state.get("scan_history"):
    with st.expander("🕒 Recent Scans This Session", expanded=False):
        for item in st.session_state["scan_history"]:
            st.write(f"• **{item['crop']}: {item['disease']}** — {item['confidence']:.1f}% Confidence")

render_footer()
