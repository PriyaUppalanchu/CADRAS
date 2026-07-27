import streamlit as st
from PIL import Image
from utils.road_utils import analyze_road

st.set_page_config(page_title="Road Analysis | CADRAS", page_icon="🛣️", layout="wide")

st.title("🛣️ Road Analysis")
st.caption("YOLOv8 (pretrained) · vehicle & pedestrian detection · traffic density estimation")
st.divider()

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Upload Road Image")
    uploaded_file = st.file_uploader(
        "Choose a road / dashcam image", type=["jpg", "jpeg", "png"], key="road_upload"
    )

    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)

        if st.button("🔍 Analyze Road Scene", type="primary", use_container_width=True):
            with st.spinner("Running YOLOv8 detection..."):
                annotated_image, road_context, detections = analyze_road(image)

            st.session_state.road_context = road_context
            st.session_state.road_detections = dict(detections)
            st.session_state.road_annotated_image = annotated_image

with col2:
    st.subheader("Detection Result")

    if st.session_state.get("road_context"):
        annotated = st.session_state.road_annotated_image
        context = st.session_state.road_context
        detections = st.session_state.road_detections

        st.image(annotated, caption="Detected Objects", use_container_width=True)

        traffic_color = {
            "Light Traffic": "🟢", "Moderate Traffic": "🟡", "Heavy Traffic": "🔴"
        }.get(context["traffic"], "⚪")

        m1, m2, m3 = st.columns(3)
        m1.metric("Traffic Density", f"{traffic_color} {context['traffic']}")
        m2.metric("Vehicles Detected", context["vehicle_count"])
        m3.metric("Pedestrian Nearby", context["pedestrian"])

        if detections:
            st.write("**Detected Objects:**")
            st.dataframe(
                {"Object": list(detections.keys()), "Count": list(detections.values())},
                use_container_width=True, hide_index=True,
            )
        else:
            st.caption("No objects detected in this image.")
    else:
        st.info("Upload a road image and click **Analyze** to see results here.")

st.divider()
st.caption("Next: head to **Risk Assessment** in the sidebar to see the combined result.")
