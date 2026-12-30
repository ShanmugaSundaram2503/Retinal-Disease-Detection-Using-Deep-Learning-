"""Streamlit app: streamlit run app.py"""
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.append(str(Path(__file__).parent / "src"))
from common import CLASSES  # noqa: E402
from gradcam import load_model, predict_with_cam  # noqa: E402

MODEL_PATH = Path(__file__).parent / "outputs" / "best_model.pt"

st.title("Retinal OCT Disease Classifier")
st.warning("Educational prototype only. It is NOT a clinical diagnostic tool.")

if not MODEL_PATH.exists():
    st.error("No trained model found. Run train.py and evaluate.py first.")
    st.stop()


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


file = st.file_uploader("Upload an OCT image", type=["jpg", "jpeg", "png"])
if file:
    try:
        image = Image.open(file)
        image.load()
    except Exception:
        st.error("This file is not a readable image.")
        st.stop()
    if min(image.size) < 100:
        st.error("Image is too small (minimum 100 pixels per side).")
        st.stop()
    model, name = get_model()
    probs, overlay = predict_with_cam(model, name, image)
    top = max(range(4), key=probs.__getitem__)
    st.subheader(f"Prediction: {CLASSES[top]} ({probs[top]:.1%})")
    if probs[top] < 0.7:
        st.info("Low confidence. Treat this result as uncertain.")
    left, right = st.columns(2)
    left.image(image, caption="Uploaded image")
    right.image(overlay, caption="Grad-CAM")
    st.bar_chart({"probability": dict(zip(CLASSES, probs))})
    st.caption(f"Model: {name}. The app cannot verify that an upload is an "
               "OCT scan.")
