import streamlit as st
from PIL import Image
from utils.driver_utils import predict_driver_activity

st.set_page_config(page_title="Driver Activity | CADRAS", page_icon="🧍", layout="wide")

st.title("🧍 Driver Activity Recognition")
st.caption("MobileNetV2 · trained on the Revitsone-5classes driver behavior dataset · ~85.6% validation accuracy")
st.divider()

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Upload Driver Image")
    uploaded_file = st.file_uploader(
        "Choose a driver-facing image", type=["jpg", "jpeg", "png"], key="driver_upload"
    )

    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)

        if st.button("🔍 Analyze Driver Activity", type="primary", use_container_width=True):
            with st.spinner("Running inference..."):
                predicted_class, confidence, context_report = predict_driver_activity(image)

            st.session_state.driver_activity = predicted_class
            st.session_state.driver_confidence = confidence
            st.session_state.driver_context_report = context_report

with col2:
    st.subheader("Prediction Result")

    if st.session_state.get("driver_activity"):
        activity = st.session_state.driver_activity
        confidence = st.session_state.driver_confidence
        report = st.session_state.driver_context_report

        risk_color = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}.get(report["Risk Level"], "⚪")

        st.metric("Predicted Activity", activity.replace("_", " ").title())
        st.progress(min(int(confidence), 100), text=f"Confidence: {confidence:.2f}%")

        st.markdown(f"""
        **Risk Level:** {risk_color} {report['Risk Level']}
        **Alert:** {report['Alert']}
        **Description:** {report['Description']}
        """)
    else:
        st.info("Upload an image and click **Analyze** to see results here.")

st.divider()
st.caption("Next: head to **Drowsiness** in the sidebar.")
