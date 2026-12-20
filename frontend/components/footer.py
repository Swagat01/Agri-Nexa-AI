"""
Agri Nexa AI — Footer Component
"""

import streamlit as st


def render_footer() -> None:
    st.markdown(
        """
        <div class="nexa-footer">
            <div>
                <strong style="color: #173D2B;">🌱 Agri Nexa AI</strong> —
                Intelligent Plant Pathology &amp; Crop Health Platform
            </div>
            <div>
                Decision-Support Advisory Only &bull; Verify critical treatments with certified agronomists.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
