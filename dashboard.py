import json

import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

from flowers import ARTIFACTS, MODEL, infer

st.set_page_config(page_title="Flower Classifier", layout="wide")
st.title("Flower Classifier")
st.caption("Five flower classes · EfficientNetB0 · Grad-CAM")


@st.cache_resource
def load():
    labels = json.loads((ARTIFACTS / "classes.json").read_text(encoding="utf-8"))
    return tf.keras.models.load_model(MODEL, compile=False), labels


if not MODEL.exists():
    st.info("Run the training pipeline to create the flower model.")
    st.stop()
uploaded = st.file_uploader("Upload a flower photo", type=["jpg", "jpeg", "png", "webp"])
if uploaded:
    model, classes = load()
    try:
        with Image.open(uploaded) as image:
            scores, original, overlay = infer(model, image)
    except (OSError, ValueError, UnidentifiedImageError):
        st.error("Upload a valid image.")
        st.stop()
    st.metric(classes[int(scores.argmax())].title(), f"{scores.max():.1%}")
    left, right = st.columns(2)
    left.image(original, caption="Input")
    right.image(overlay, caption="Grad-CAM for predicted class")
    st.bar_chart(pd.Series(scores, index=classes, name="Confidence"))
