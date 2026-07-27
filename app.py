import streamlit as st

st.set_page_config(
    page_title="CADRAS | Driver Risk Assessment",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session state initialization (shared across all pages)
# ---------------------------------------------------------------------------
for key in ["driver_activity", "driver_confidence", "eye_state", "eye_confidence",
            "road_context", "road_detections"]:
    if key not in st.session_state:
        st.session_state[key] = None

# ---------------------------------------------------------------------------
# Global styling
# ---------------------------------------------------------------------------
st.markdown("""
    <style>
        .main-title {
            font-size: 2.4rem;
            font-weight: 700;
            margin-bottom: 0;
        }
        .subtitle {
            font-size: 1.05rem;
            color: #8a8f98;
            margin-top: 0;
        }
        .module-card {
            background-color: rgba(120,120,120,0.08);
            border-radius: 14px;
            padding: 22px 24px;
            border: 1px solid rgba(120,120,120,0.18);
            height: 100%;
        }
        .module-card h3 {
            margin-top: 0;
        }
        .status-pill {
            display: inline-block;
            padding: 3px 12px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .status-done { background-color: #1f7a3f33; color: #2fb35c; }
        .status-pending { background-color: #7a1f1f33; color: #e0524f; }
    </style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">🚗 CADRAS</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Context-Aware Driver Risk Assessment System — '
    'Deep Learning &amp; Computer Vision</p>',
    unsafe_allow_html=True,
)
st.divider()

st.write(
    "CADRAS analyzes **driver behavior**, **eye-state drowsiness**, and "
    "**road conditions** from images, then fuses them into a single, "
    "explainable driving risk score. Use the sidebar to move through each "
    "module, then finish at **Risk Assessment** to see the combined result."
)

st.write("")

cols = st.columns(4)

def status_pill(done):
    return (
        '<span class="status-pill status-done">✓ Analyzed</span>'
        if done else
        '<span class="status-pill status-pending">Pending</span>'
    )

with cols[0]:
    st.markdown(f"""
        <div class="module-card">
            <h3>🧍 Driver Activity</h3>
            <p>MobileNetV2 · 5-class behavior recognition</p>
            {status_pill(st.session_state.driver_activity is not None)}
        </div>
    """, unsafe_allow_html=True)

with cols[1]:
    st.markdown(f"""
        <div class="module-card">
            <h3>😴 Drowsiness</h3>
            <p>MobileNetV2 · eye-state detection</p>
            {status_pill(st.session_state.eye_state is not None)}
        </div>
    """, unsafe_allow_html=True)

with cols[2]:
    st.markdown(f"""
        <div class="module-card">
            <h3>🛣️ Road Analysis</h3>
            <p>YOLOv8 · vehicle &amp; traffic density detection</p>
            {status_pill(st.session_state.road_context is not None)}
        </div>
    """, unsafe_allow_html=True)

with cols[3]:
    all_done = all([
        st.session_state.driver_activity is not None,
        st.session_state.eye_state is not None,
        st.session_state.road_context is not None,
    ])
    st.markdown(f"""
        <div class="module-card">
            <h3>⚠️ Risk Assessment</h3>
            <p>Context Fusion + Dynamic Risk Engine</p>
            {status_pill(all_done)}
        </div>
    """, unsafe_allow_html=True)

st.write("")
st.info("👈 Start with **Driver Activity** in the sidebar, then work through each module.")
