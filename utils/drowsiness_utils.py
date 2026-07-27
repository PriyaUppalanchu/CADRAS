"""
Driver Drowsiness (Eye State) Detection utilities.

Model: MobileNetV2 (transfer learning), binary sigmoid output
Trained on the MRL Eye Dataset.

IMPORTANT FIX:
Your training notebook's own printed output confirmed:
    train_generator.class_indices -> {'close eyes': 0, 'open eyes': 1}

This means the sigmoid output is P(open eyes), NOT P(closed eyes).
The old logic ("probability >= 0.5 -> Closed") was inverted, which is why
"texting_phone" style misclassifications were happening on the drowsiness
side too. The corrected rule is:

    probability >= 0.5  -> Open
    probability <  0.5  -> Closed
"""

import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image

MODEL_PATH = "models/eye_state_model_final.keras"
IMG_SIZE = (224, 224)


@st.cache_resource(show_spinner="Loading drowsiness detection model...")
def load_drowsiness_model():
    return load_model(MODEL_PATH)


def predict_drowsiness(pil_image: Image.Image):
    """
    Runs inference on a PIL image of an eye crop and returns:
        eye_state (str: 'Open' or 'Closed'), confidence (float, 0-100)
    """
    model = load_drowsiness_model()

    img = pil_image.convert("RGB").resize(IMG_SIZE)
    img_array = np.array(img).astype("float32")
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    probability = float(model.predict(img_array, verbose=0)[0][0])

    if probability >= 0.5:
        eye_state = "Open"
        confidence = probability * 100
    else:
        eye_state = "Closed"
        confidence = (1 - probability) * 100

    return eye_state, confidence
