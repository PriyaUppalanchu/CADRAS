import streamlit as st
from PIL import Image
from utils.drowsiness_utils import predict_drowsiness

st.set_page_config(page_title="Drowsiness | CADRAS", page_icon="😴", layout="wide")

st.title("😴 Drowsiness Detection")
st.caption("MobileNetV2 · trained on the MRL Eye Dataset · ~99% validation accuracy")
st.divider()

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Upload Eye Image")
    st.caption("For best results, upload a cropped image of the driver's eye region.")
    uploaded_file = st.file_uploader(
        "Choose an eye image", type=["jpg", "jpeg", "png"], key="eye_upload"
    )

    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)

        if st.button("🔍 Analyze Eye State", type="primary", use_container_width=True):
            with st.spinner("Running inference..."):
                eye_state, confidence = predict_drowsiness(image)

            st.session_state.eye_state = eye_state
            st.session_state.eye_confidence = confidence

with col2:
    st.subheader("Prediction Result")

    if st.session_state.get("eye_state"):
        eye_state = st.session_state.eye_state
        confidence = st.session_state.eye_confidence

        if eye_state == "Closed":
            st.metric("Eye State", "🔴 Closed")
            st.warning("Eyes are closed — possible drowsiness detected.")
        else:
            st.metric("Eye State", "🟢 Open")
            st.success("Driver's eyes are open.")

        st.progress(min(int(confidence), 100), text=f"Confidence: {confidence:.2f}%")
    else:
        st.info("Upload an image and click **Analyze** to see results here.")

st.divider()
st.caption("Next: head to **Road Analysis** in the sidebar.")
