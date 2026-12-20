"""
Agri Nexa AI — Clean Navigation Component
"""

import streamlit as st

from frontend.api_client import client
from frontend.config import CSS_FILE, PALETTE


def inject_custom_css() -> None:
    if CSS_FILE.exists():
        with open(CSS_FILE, "r") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def render_navbar(active_page: str = "Home") -> None:
    inject_custom_css()

    if "service_ready" not in st.session_state:
        health = client.check_health()
        st.session_state["service_ready"] = bool(
            health.success and health.data and health.data.get("status") in ("healthy", "degraded")
        )

    is_online = st.session_state["service_ready"]
    status_class = "status-online" if is_online else "status-offline"
    status_text = "AI Ready" if is_online else "Waking Up"

    st.markdown(
        f"""
        <div class="nexa-navbar">
            <a href="/" class="nexa-nav-brand">
                <span>🌱</span>
                <span>Agri Nexa <span style="color: {PALETTE['sage_green']}; font-weight: 500;">AI</span></span>
            </a>
            <div class="nexa-status-badge {status_class}">
                <span style="width: 8px; height: 8px; border-radius: 50%; background: {'#2E7D32' if is_online else '#E65100'}; display: inline-block;"></span>
                <span>{status_text}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.page_link("app.py", label="Overview", icon="🏠")
    with c2:
        st.page_link("pages/1_🍃_Plant_Disease_Detection.py", label="Leaf Disease AI", icon="🍃")
    with c3:
        st.page_link("pages/2_🌿_Crop_Health_Analysis.py", label="Crop Health AI", icon="🌿")
    with c4:
        st.page_link("pages/3_📚_Crop_Care_Guide.py", label="Crop Care Guide", icon="📚")

    st.markdown("<div style='margin-bottom: 1.5rem;'></div>", unsafe_allow_html=True)
