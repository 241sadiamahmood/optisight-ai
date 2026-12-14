import matplotlib.cm as cm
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
    cam_pil = Image.fromarray(np.uint8(255 * cam)).resize((224, 224), Image.BILINEAR)
    heatmap = np.uint8(cm.jet(np.array(cam_pil) / 255.0)[:, :, :3] * 255)
    base_rgb = np.clip(img_array[0] * 255.0, 0, 255)
    return np.uint8(0.6 * base_rgb + 0.4 * heatmap)

uploaded = st.file_uploader("Upload Retinal Image (PNG/JPG)", type=["png", "jpg", "jpeg"])

if uploaded:
    img_rgb = np.array(Image.open(uploaded).convert("RGB").resize((224, 224)))
    inp = np.expand_dims(img_rgb.astype("float32") / 255.0, axis=0)
    prob = float(model.predict(inp, verbose=0)[0][0])
    overlay = make_gradcam(inp)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(img_rgb, caption="Input Fundus Scan", use_container_width=True)
    with c2:
        st.image(overlay, caption="Grad-CAM Attention Heatmap", use_container_width=True)
    with c3:
        st.subheader("Triage Result")
        if prob >= 0.5:
            st.error(f"Referable DR (Risk Score: {prob * 100:.1f}%)")
            st.write("Action: Refer to an ophthalmologist for dilated retinal evaluation.")
        else:
            st.success(f"Non-Referable DR (Risk Score: {prob * 100:.1f}%)")
            st.write("Action: Continue routine annual diabetic retinal screening.")

