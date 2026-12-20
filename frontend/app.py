"""
Agri Nexa AI — Main Homepage
===========================
Clean, Apple-inspired precision agriculture interface focused strictly on
Plant Disease Detection and Crop Health Assessment without developer clutter.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from frontend.components.footer import render_footer
from frontend.components.navbar import render_navbar
from frontend.config import PALETTE

st.set_page_config(
    page_title="Agri Nexa AI — Plant Disease Detection & Crop Health",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed",
)

render_navbar(active_page="Home")

# 1. Hero Banner
st.markdown(
    """
    <div class="nexa-hero">
        <div class="nexa-hero-badge">
            <span>✨</span>
            <span>SMART PLANT PATHOLOGY &amp; FIELD HEALTH</span>
        </div>
        <div class="nexa-hero-title">
            Detect Leaf Diseases.<br>Protect Crop Health.
        </div>
        <div class="nexa-hero-subtitle">
            Instant visual leaf disease diagnosis with highlighted lesion focus maps, paired with
            soil moisture, nutrient, and chlorophyll health assessment—built for clarity in the field.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

cta1, cta2, cta3 = st.columns([1.4, 1.4, 1.4])
with cta1:
    if st.button("🍃 Scan Leaf Photo", use_container_width=True):
        st.switch_page("pages/1_🍃_Plant_Disease_Detection.py")
with cta2:
    if st.button("🌿 Assess Crop Health", use_container_width=True):
        st.switch_page("pages/2_🌿_Crop_Health_Analysis.py")
with cta3:
    if st.button("📚 Explore Care Guide", use_container_width=True):
        st.switch_page("pages/3_📚_Crop_Care_Guide.py")

st.markdown("<div style='margin-bottom: 2.75rem;'></div>", unsafe_allow_html=True)

# 2. Core Platform Capabilities
st.markdown(
    """
    <div class="nexa-section-header">
        <div class="nexa-section-tag">Core Capabilities</div>
        <div class="nexa-section-title">Everything Needed for Preventive Crop Care</div>
        <div class="nexa-section-desc">
            Catch foliar infections early from a leaf photograph and monitor root-zone vitality before stress impacts yield.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

f1, f2 = st.columns(2)

with f1:
    st.markdown(
        """
        <div class="nexa-card">
            <div class="nexa-card-icon">🍃</div>
            <div class="nexa-card-title">Plant Disease Detection</div>
            <div class="nexa-card-desc">
                Upload a close-up leaf photo to screen across 16 healthy and diseased crop conditions
                spanning Apple, Corn, Grape, Bell Pepper, Potato, and Tomato—complete with visual
                attention heatmaps highlighting symptomatic spots.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Open Leaf Scanner →", key="home_btn_dis", use_container_width=True):
        st.switch_page("pages/1_🍃_Plant_Disease_Detection.py")

with f2:
    st.markdown(
        """
        <div class="nexa-card">
            <div class="nexa-card-icon">🌿</div>
            <div class="nexa-card-title">Crop Health &amp; Stress Assessment</div>
            <div class="nexa-card-desc">
                Analyze soil moisture, N-P-K nutrients, soil pH, light exposure, and chlorophyll levels
                to classify plot vitality (<em>Healthy</em>, <em>Moderate Stress</em>, or <em>High Stress</em>)
                with step-by-step field remediation actions.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Open Crop Health Studio →", key="home_btn_health", use_container_width=True):
        st.switch_page("pages/2_🌿_Crop_Health_Analysis.py")

st.markdown("<div style='margin-bottom: 3rem;'></div>", unsafe_allow_html=True)

# 3. Simple 3-Step Workflow
st.markdown(
    """
    <div class="nexa-section-header">
        <div class="nexa-section-tag">Simple 3-Step Workflow</div>
        <div class="nexa-section-title">From Field Observation to Actionable Care</div>
    </div>
    """,
    unsafe_allow_html=True,
)

s1, s2, s3 = st.columns(3)
steps_info = [
    ("01", "Upload Leaf or Plot Data", "Capture a close-up foliar photograph or enter soil moisture, N-P-K, pH, and chlorophyll readings."),
    ("02", "Inspect Visual Focus & Risk", "Review the predicted crop condition, lesion focus heatmap, vitality score, and stress root causes."),
    ("03", "Apply Targeted Crop Care", "Follow clear cultural prevention steps and soil conditioning recommendations for healthier yields."),
]
for col_w, (num, heading, body) in zip([s1, s2, s3], steps_info):
    with col_w:
        st.markdown(
            f"""
            <div style="background: white; border: 1px solid rgba(23,61,43,0.08); border-radius: 20px; padding: 1.75rem; height: 100%;">
                <div style="font-size: 1.85rem; font-weight: 800; color: {PALETTE['sage_green']}; margin-bottom: 0.45rem;">{num}</div>
                <div style="font-size: 1.18rem; font-weight: 700; color: {PALETTE['forest_green']}; margin-bottom: 0.65rem;">{heading}</div>
                <div style="font-size: 0.94rem; color: {PALETTE['muted_grey']}; line-height: 1.55;">{body}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

render_footer()
