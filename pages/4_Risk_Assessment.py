import streamlit as st
import matplotlib.pyplot as plt
from utils.fusion_utils import (
    build_context_data,
    assess_risk,
    generate_alert,
    generate_explanation,
    generate_context,
)

st.set_page_config(page_title="Risk Assessment | CADRAS", page_icon="⚠️", layout="wide")

st.title("⚠️ CADRAS Risk Assessment Dashboard")
st.caption("Context Fusion Engine → Dynamic Risk Assessment → Alert Generation → Explainable AI")
st.divider()

required = {
    "Driver Activity": st.session_state.get("driver_activity"),
    "Eye State": st.session_state.get("eye_state"),
    "Road Analysis": st.session_state.get("road_context"),
}
missing = [name for name, value in required.items() if value is None]

if missing:
    st.warning(
        f"Missing input from: **{', '.join(missing)}**. "
        "Please complete those modules first (see sidebar)."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Run the fusion + risk + alert pipeline
# ---------------------------------------------------------------------------
context_data = build_context_data(
    driver_activity=st.session_state.driver_activity,
    road_context=st.session_state.road_context,
    eye_state=st.session_state.eye_state,
)
risk_output = assess_risk(context_data)
alert = generate_alert(risk_output)
explanation = generate_explanation(context_data, risk_output)

level_colors = {
    "Low": ("#1f7a3f", "🟢"),
    "Medium": ("#b8860b", "🟡"),
    "High": ("#c0392b", "🔴"),
    "Critical": ("#8b0000", "🚨"),
}
color, emoji = level_colors.get(risk_output["Risk Level"], ("#666", "⚪"))

# ---------------------------------------------------------------------------
# Top summary banner
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div style="background-color:{color}22; border:1px solid {color};
                border-radius:14px; padding:20px 24px; margin-bottom:20px;">
        <h2 style="margin:0; color:{color};">{emoji} {alert['Alert']}</h2>
        <p style="margin:6px 0 0 0; font-size:1.05rem;">{alert['Recommended Action']}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Metrics row
# ---------------------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4)
m1.metric("Risk Score", f"{risk_output['Risk Score']}/100")
m2.metric("Risk Level", f"{emoji} {risk_output['Risk Level']}")
m3.metric("Alert Priority", alert["Priority"])
m4.metric("Severity", alert["Severity"])

st.divider()

# ---------------------------------------------------------------------------
# Context + risk score chart
# ---------------------------------------------------------------------------
left, right = st.columns([1, 1])

with left:
    st.subheader("📋 Driving Context")
    ctx = context_data["context"]
    st.markdown(f"""
    | Factor | Value |
    |---|---|
    | Driver Activity | `{ctx['Driver Activity']}` |
    | Eye State | `{ctx['Eye State']}` |
    | Traffic | `{ctx['Traffic']}` |
    | Road Type | `{ctx['Road Type']}` |
    | Lane Visibility | `{ctx['Lane Visibility']}` |
    | Pedestrian Nearby | `{ctx['Pedestrian']}` |
    """)

    st.subheader("🏷️ Detected Situations")
    for label in context_data["labels"]:
        st.markdown(f"- {label}")

with right:
    st.subheader("📊 Risk Score")
    fig, ax = plt.subplots(figsize=(6, 1.6))
    ax.barh(["Risk Score"], [risk_output["Risk Score"]], color=color)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Score")
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader("🧠 AI Explanation")
    for point in explanation:
        st.markdown(f"- {point}")

st.divider()

with st.expander("📄 Full Alert Report (raw)"):
    st.json(alert)

st.caption(f"Generated: {alert['Timestamp']}")
