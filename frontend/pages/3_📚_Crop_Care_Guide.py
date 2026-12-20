"""
Agri Nexa AI — Supported Crops & Preventive Care Guide
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from frontend.components.footer import render_footer
from frontend.components.navbar import render_navbar
from src.plant_disease.knowledge_base import DISEASE_KNOWLEDGE_BASE

st.set_page_config(
    page_title="Crop Care Guide • Agri Nexa AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed",
)

render_navbar(active_page="Guide")

st.markdown(
    """
    <div style="margin-bottom: 2rem;">
        <div class="nexa-section-tag">Agronomy Knowledge Base</div>
        <h1 style="font-size: 2.5rem; font-weight: 800; color: #173D2B; margin-bottom: 0.4rem;">
            Supported Crops &amp; Preventive Care Guide
        </h1>
        <p style="font-size: 1.05rem; color: #6E7B72; max-width: 740px; line-height: 1.6;">
            Browse foliar symptoms, causal agents, and practical prevention practices across all 16 supported plant conditions.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

c_search, c_filter = st.columns([3, 1])
with c_search:
    query = st.text_input("Search crop or condition (e.g. Tomato, Blight, Apple, Healthy)", "").strip().lower()
with c_filter:
    cond_filter = st.selectbox("Filter Condition", ["All", "Healthy", "Diseased"])

items = list(DISEASE_KNOWLEDGE_BASE.values())
filtered = [
    item for item in items
    if (cond_filter == "All" or item["condition"] == cond_filter)
    and (
        not query
        or query in f"{item['crop']} {item['disease']} {item['pathogen']} {item['symptoms']}".lower()
    )
]

if not filtered:
    st.info("No matching conditions found for your search filter.")
else:
    cols = st.columns(2)
    for idx, item in enumerate(filtered):
        is_h = item["condition"] == "Healthy"
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="nexa-card">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.45rem;">
                        <strong style="font-size: 1.15rem; color: #173D2B;">{item['crop']}: {item['disease']}</strong>
                        <span style="padding: 0.25rem 0.65rem; border-radius: 9999px; font-size: 0.74rem; font-weight: 700; background: {'rgba(46,125,50,0.15)' if is_h else 'rgba(198,40,40,0.14)'}; color: {'#1B5E20' if is_h else '#B71C1C'};">
                            {item['condition'].upper()}
                        </span>
                    </div>
                    <div style="font-size: 0.84rem; color: #7D9B79; font-weight: 600; margin-bottom: 0.5rem;">
                        Causal Agent: {item['pathogen']}
                    </div>
                    <p style="font-size: 0.92rem; color: #4A554E; margin-bottom: 0.4rem;">
                        <strong>Symptoms:</strong> {item['symptoms']}
                    </p>
                    <p style="font-size: 0.92rem; color: #4A554E;">
                        <strong>Care &amp; Prevention:</strong> {item['prevention']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

render_footer()
