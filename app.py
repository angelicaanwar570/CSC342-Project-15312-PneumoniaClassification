import json

import keras
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Pneumonia X-ray Classifier", layout="wide")


@st.cache_resource
def load_model():
    return keras.models.load_model("models/trained_model.keras")


st.title("Pneumonia detection from chest X-rays")
st.warning("Educational demonstration only. This is not a diagnostic tool.")

predict_tab, about_tab, results_tab = st.tabs(["Predict", "About", "Model results"])

with predict_tab:
    file = st.file_uploader("Upload a frontal chest X-ray (JPG or PNG)",
                            type=["jpg", "jpeg", "png"])
    if file:
        try:
            img = Image.open(file).convert("RGB")
        except Exception:
            st.error("This file could not be read as an image. Upload a valid JPG or PNG.")
            st.stop()
        if min(img.size) < 100:
            st.error("The image is too small. Use one at least 100 × 100 pixels.")
            st.stop()
        rgb = np.asarray(img, dtype="float32")
        if np.mean(rgb.max(axis=2) - rgb.min(axis=2)) > 15:
            st.error("This looks like a colour image, not an X-ray. Upload a greyscale chest X-ray.")
            st.stop()

        left, right = st.columns(2)
        left.image(img, caption="Uploaded image")
        x = np.asarray(img.resize((224, 224), Image.BILINEAR), dtype="float32")[None]
        try:
            p = float(load_model().predict(x, verbose=0)[0, 0])
        except Exception as e:
            st.error(f"The model could not run: {e}")
            st.stop()
        label = "Pneumonia" if p >= 0.5 else "Normal"
        right.subheader(f"Prediction: {label}")
        right.metric("Model score for pneumonia", f"{p:.1%}")
        right.progress(p)
        right.caption("A score of 50% or more is labelled pneumonia. "
                      "The score is not a calibrated probability.")

with about_tab:
    st.markdown("""
**Problem.** Pneumonia is a serious lung infection, often checked with a chest X-ray.
The input is an X-ray image and the output is Normal or Pneumonia.

**Dataset.** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia),
pediatric frontal X-rays, re-split 70/15/15 by patient.

**Model.** MobileNetV2 pretrained on ImageNet, first as a frozen feature extractor,
then fine-tuned on its last 30 layers (BatchNorm kept in inference mode).
""")

with results_tab:
    try:
        with open("results/metrics.json") as f:
            data = json.load(f)
        st.subheader("Test set comparison")
        st.dataframe(pd.DataFrame(data["models"]).T)
        st.subheader("Images per split")
        st.dataframe(pd.DataFrame(data["split"]).T)
        for tag in ("cnn", "frozen", "fine_tuned"):
            st.subheader(tag.replace("_", " ").capitalize())
            for col, kind in zip(st.columns(3), ("loss", "accuracy", "confusion")):
                col.image(f"results/{tag}_{kind}.png")
    except (OSError, KeyError, ValueError):
        st.info("Result files are missing. Add the results folder from training.")
