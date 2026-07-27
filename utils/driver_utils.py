"""
Driver Activity Recognition utilities.

Model: MobileNetV2 (transfer learning), 5-class softmax
Trained on the Revitsone-5classes driver behavior dataset.

Class order confirmed from the training notebook's LabelEncoder output:
    0 -> other_activities
    1 -> safe_driving
    2 -> talking_phone
    3 -> texting_phone
    4 -> turning
"""

import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image

MODEL_PATH = "models/cadras_driver_behavior_model.keras"
IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "other_activities",
    "safe_driving",
    "talking_phone",
    "texting_phone",
    "turning",
]

# Maps each activity to a human-readable context report used by the fusion engine
CONTEXT_MAPPING = {
    "safe_driving": {
        "Risk Level": "Low",
        "Alert": "No Alert",
        "Description": "Driver is focused on the road.",
    },
    "texting_phone": {
        "Risk Level": "High",
        "Alert": "Driver Distraction",
        "Description": "Driver is texting while driving.",
    },
    "talking_phone": {
        "Risk Level": "Medium",
        "Alert": "Driver Distraction",
        "Description": "Driver is talking on the phone.",
    },
    "turning": {
        "Risk Level": "Medium",
        "Alert": "Vehicle Maneuver",
        "Description": "Vehicle is performing a turning maneuver.",
    },
    "other_activities": {
        "Risk Level": "Medium",
        "Alert": "Attention Required",
        "Description": "Driver is engaged in another activity.",
    },
}


@st.cache_resource(show_spinner="Loading driver behavior model...")
def load_driver_model():
    """Cached so the .keras file is loaded only once per session."""
    return load_model(MODEL_PATH)


def predict_driver_activity(pil_image: Image.Image):
    """
    Runs inference on a PIL image and returns:
        predicted_class (str), confidence (float, 0-100), context_report (dict)
    """
    model = load_driver_model()

    img = pil_image.convert("RGB").resize(IMG_SIZE)
    img_array = np.array(img).astype("float32")
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    prediction = model.predict(img_array, verbose=0)
    predicted_index = int(np.argmax(prediction))
    confidence = float(np.max(prediction) * 100)
    predicted_class = CLASS_NAMES[predicted_index]

    context_report = CONTEXT_MAPPING[predicted_class]

    return predicted_class, confidence, context_report
