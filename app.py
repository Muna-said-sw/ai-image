# =============================================================================
# AI-Generated Image Detector - Streamlit App (CSDS4208)
# Run: streamlit run app.py
# =============================================================================

# Import Libraries
import json
from pathlib import Path

import matplotlib.cm as cm
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

IMG_SIZE = 32
THUMB = 110                      # size of the example images in the Dataset tab (pixels)
SHOW = 220                       # size of the images in the Prediction tab (pixels)
CLASS_NAMES = ["REAL", "FAKE"]


# Load the trained model and its results (only once)
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("artifacts/fake_detector.keras")


@st.cache_data
def load_metrics():
    with open("artifacts/metrics.json") as f:
        return json.load(f)


def thumbnail(path):
    return Image.open(path).convert("RGB").resize((THUMB, THUMB), Image.BICUBIC)


# Grad-CAM: which parts of the image made the model decide?
def grad_cam(model, img_array):
    grad_model = tf.keras.Model(model.inputs[0],
                                [model.get_layer("last_conv").output, model.outputs[0]])
    with tf.GradientTape() as tape:
        conv_output, prediction = grad_model(img_array, training=False)
        prob_fake = prediction[:, 0]
        score = tf.where(prob_fake >= 0.5, prob_fake, 1 - prob_fake)   # explain the predicted class
    grads = tape.gradient(score, conv_output)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))                     # importance of each filter
    heatmap = tf.nn.relu(tf.reduce_sum(conv_output[0] * weights, axis=-1)).numpy()
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    return heatmap, float(prob_fake[0])


# Enlarge a small image smoothly, and draw the heatmap on top of it
def enlarge(img):
    return img.convert("RGB").resize((SHOW, SHOW), Image.BICUBIC)


def draw_heatmap(img, heatmap):
    colored = Image.fromarray((cm.jet(heatmap)[:, :, :3] * 255).astype("uint8"))
    return Image.blend(enlarge(img), colored.resize((SHOW, SHOW), Image.BICUBIC), 0.45)


model = load_model()
metrics = load_metrics()

# App Information
st.set_page_config(page_title="AI Image Detector", page_icon="🤖", layout="wide")
st.title("🤖 Real or AI-Generated? Image Detector")
st.write("Fake images made by AI tools are used in fake news and scams. A **Convolutional Neural "
         "Network (CNN)** decides whether an image is a **real photo** or **AI-generated**, and a "
         "**Grad-CAM heatmap** shows which parts of the image it looked at.")

tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Evaluation", "📁 Dataset"])

# Tab 1: Prediction - upload one or more images and detect them
with tab1:
    st.subheader("Upload images to check")
    uploaded_files = st.file_uploader("Choose images (jpg, jpeg, png)", type=["jpg", "jpeg", "png"],
                                      accept_multiple_files=True)

    if not uploaded_files:
        st.info("Upload one or more images. Tip: images from the folders data/test/REAL and "
                "data/test/FAKE were never seen during training, so they are good for testing.")
    else:
        for f in uploaded_files:
            image = Image.open(f).convert("RGB")

            # Preprocess exactly like in training: resize to 32 x 32 and divide by 255
            small = image.resize((IMG_SIZE, IMG_SIZE))
            img_array = np.expand_dims(np.array(small) / 255.0, axis=0).astype("float32")

            # Predict + Grad-CAM
            heatmap, prob_fake = grad_cam(model, img_array)

            st.markdown(f"**{f.name}**")
            col1, col2, col3 = st.columns(3)
            preview = image if image.width >= SHOW else enlarge(image)
            col1.image(preview, caption="1. Your image", width=SHOW)
            col2.image(enlarge(small), caption="2. What the model sees (32 x 32)", width=SHOW)
            col3.image(draw_heatmap(small, heatmap), caption="3. Grad-CAM: red = most important", width=SHOW)

            if prob_fake >= 0.5:
                st.error(f"🤖 **AI-generated (FAKE)** - confidence {prob_fake:.0%}")
            else:
                st.success(f"📷 **Real photo (REAL)** - confidence {1 - prob_fake:.0%}")
            st.progress(prob_fake, text=f"Probability of AI-generated: {prob_fake:.0%}")
            st.divider()

        st.caption("The model was trained on 32 x 32 images whose fakes were made by Stable Diffusion 1.4, "
                   "so large photos or images from other AI tools may be classified less reliably.")

# Tab 2: Evaluation
with tab2:
    st.subheader("Test set results (1,800 images)")
    st.dataframe(pd.DataFrame(metrics["test"]).T.style.format("{:.2%}"))
    st.write(f"Epochs trained (EarlyStopping): **{metrics['epochs_trained']}**")
    col1, col2 = st.columns([2, 1])
    col1.image("artifacts/training_curves.png", caption="Training vs. validation")
    col2.image("artifacts/confusion_matrix.png", caption="Confusion matrix")

# Tab 3: Dataset
with tab3:
    st.subheader("Dataset: CIFAKE")
    st.write("Real photos from CIFAR-10 and AI-generated images of the same 10 classes made with "
             "Stable Diffusion 1.4. A balanced sample of 12,000 images (32 x 32) was split "
             "70% / 15% / 15% (random_state=42).")
    counts = {split: {c: len(list(Path(f"data/{split}/{c}").glob("*.jpg"))) for c in CLASS_NAMES}
              for split in ["train", "val", "test"]}
    st.dataframe(pd.DataFrame(counts).T)
    for label in CLASS_NAMES:
        st.write(f"Examples: **{label}**")
        cols = st.columns(8)
        for col, f in zip(cols, sorted(Path(f"data/train/{label}").glob("*.jpg"))[:8]):
            col.image(thumbnail(f))