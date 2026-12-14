import datetime
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="OptiSight AI | Diabetic Retinopathy Screening", layout="wide")
st.title("OptiSight AI — Diabetic Retinopathy Triage")
st.caption("Cloud IoMT Screening Prototype | MobileNetV2 + Grad-CAM Lesion Heatmap")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("optisight_model.keras")

model = load_model()

if "history" not in st.session_state:
    st.session_state.history = []

def jet_colormap(gray_2d):
    r = np.clip(1.5 - np.abs(4.0 * gray_2d - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * gray_2d - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * gray_2d - 1.0), 0.0, 1.0)
    return np.uint8(np.stack([r, g, b], axis=-1) * 255.0)

def make_gradcam(img_array):
    base_layer = model.get_layer("mobilenetv2_1.00_224")
    conv_model = tf.keras.Model(base_layer.inputs, base_layer.get_layer("Conv_1").output)
    x = tf.cast(img_array, tf.float32)
    with tf.GradientTape() as tape:
        conv_out = conv_model(x)
        tape.watch(conv_out)
        pooled = model.get_layer("global_average_pooling2d")(conv_out)
        pred = model.get_layer("dense")(pooled)
    grads = tape.gradient(pred, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = np.maximum(tf.reduce_sum(conv_out[0] * weights, axis=-1).numpy(), 0)
    cam = cam / (cam.max() + 1e-8)
    cam_resized = np.array(Image.fromarray(np.uint8(255 * cam)).resize((224, 224), Image.BILINEAR)) / 255.0
    heatmap = jet_colormap(cam_resized)
    base_rgb = np.clip(img_array[0] * 255.0, 0, 255)
    return np.uint8(0.6 * base_rgb + 0.4 * heatmap)

uploaded_files = st.file_uploader(
    "Upload One or More Retinal Images (PNG/JPG)",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True,
)

if uploaded_files:
    seen_names = {item["name"] for item in st.session_state.history}
    for f in uploaded_files:
        if f.name not in seen_names:
            img_rgb = np.array(Image.open(f).convert("RGB").resize((224, 224)))
            inp = np.expand_dims(img_rgb.astype("float32") / 255.0, axis=0)
            prob = float(model.predict(inp, verbose=0)[0][0])
            overlay = make_gradcam(inp)
            st.session_state.history.insert(0, {
                "name": f.name,
                "time": datetime.datetime.now().strftime("%H:%M:%S"),
                "scan": img_rgb,
                "heatmap": overlay,
                "prob": prob,
            })

if st.session_state.history:
    if st.button("Clear Screening History"):
        st.session_state.history = []
        st.rerun()

    for idx, item in enumerate(st.session_state.history):
        st.divider()
        st.subheader(f"Scan #{len(st.session_state.history) - idx}: {item['name']} ({item['time']})")
        c1, c2 = st.columns(2)
        with c1:
            st.image(item["scan"], caption="Input Fundus Scan", use_container_width=True)
        with c2:
            st.image(item["heatmap"], caption="Grad-CAM Attention Heatmap", use_container_width=True)
        if item["prob"] >= 0.5:
            st.error(f"Referable DR (Risk Score: {item['prob'] * 100:.1f}%) — Refer to ophthalmologist for dilated retinal evaluation.")
        else:
            st.success(f"Non-Referable DR (Risk Score: {item['prob'] * 100:.1f}%) — Continue routine annual diabetic retinal screening.")

