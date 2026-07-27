"""
Road Analysis utilities.

Uses YOLOv8n (pretrained on COCO) to detect vehicles/pedestrians in a road
image and derives a simple traffic-density + context report, matching the
logic used in the training notebook's Road Analysis module.
"""

import cv2
import numpy as np
import streamlit as st
from collections import Counter
from ultralytics import YOLO
from PIL import Image

MODEL_PATH = "yolov8n.pt"  # auto-downloads on first run if not present locally

# COCO classes we treat as "vehicles" for traffic density counting
VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle"}
PEDESTRIAN_CLASSES = {"person"}


@st.cache_resource(show_spinner="Loading YOLOv8 road analysis model...")
def load_road_model():
    return YOLO(MODEL_PATH)


def analyze_road(pil_image: Image.Image):
    """
    Runs YOLOv8 detection on a road image and returns:
        annotated_image (np.ndarray, RGB) - image with bounding boxes drawn
        road_context (dict) - traffic / pedestrian / vehicle-count summary
        detections (Counter) - object class -> count
    """
    model = load_road_model()

    img_bgr = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)

    results = model(img_bgr, verbose=False)
    boxes = results[0].boxes

    detections = Counter()
    vehicle_count = 0
    pedestrian_present = "No"

    for box in boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        detections[class_name] += 1

        if class_name in VEHICLE_CLASSES:
            vehicle_count += 1
        if class_name in PEDESTRIAN_CLASSES:
            pedestrian_present = "Yes"

    # Traffic density logic (matches training notebook)
    if vehicle_count <= 2:
        traffic = "Light Traffic"
    elif vehicle_count <= 5:
        traffic = "Moderate Traffic"
    else:
        traffic = "Heavy Traffic"

    annotated_bgr = results[0].plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    road_context = {
        "traffic": traffic,
        "road_type": "Highway",       # static placeholder — no road-type classifier trained yet
        "lane_visibility": "Good",    # static placeholder — no lane visibility classifier trained yet
        "pedestrian": pedestrian_present,
        "vehicle_count": vehicle_count,
    }

    return annotated_rgb, road_context, detections
