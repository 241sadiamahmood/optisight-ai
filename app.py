import datetime
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="OptiSight AI | Retinal Screening",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
.hero-box {
    background: linear-gradient(135deg, #0f4c81 0%, #008080 100%);
    padding: 1.4rem 1.6rem;
    border-radius: 14px;
    color: white;
    margin-bottom: 1.2rem;
}
.hero-box h1 { margin: 0; font-size: 1.75rem; color: white; }
.hero-box p { margin: 0.35rem 0 0 0; opacity: 0.92; font-size: 0.95rem; }
.metric-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.8rem;
}
</style>
<div class="hero-box">
    <h1>👁️ OptiSight AI — Diabetic Retinopathy Triage</h1>
    <p>Cloud IoMT Screening Portal • MobileNetV2 Deep Learning + Grad-CAM Lesion Explainability</p>
</div>
""", unsafe_allow_html=True)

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

with st.expander("🏥 Patient & Clinic Details (Optional)", expanded=True):
    col_a, col_b = st.columns(2)
    with col_a:
        patient_id = st.text_input("Patient ID / MR#", value="PT-001")
    with col_b:
        clinic_name = st.text_input("Clinic / Screening Node", value="Karachi Primary Eye Clinic")

uploaded_files = st.file_uploader(
    "📤 Upload Fundus Scan(s) (PNG / JPG)",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True,
)

if uploaded_files:
    seen_keys = {item["key"] for item in st.session_state.history}
    for f in uploaded_files:
        key = f"{patient_id}_{f.name}"
        if key not in seen_keys:
            img_rgb = np.array(Image.open(f).convert("RGB").resize((224, 224)))
            inp = np.expand_dims(img_rgb.astype("float32") / 255.0, axis=0)
            prob = float(model.predict(inp, verbose=0)[0][0])
            overlay = make_gradcam(inp)
            st.session_state.history.insert(0, {
                "key": key,
                "patient_id": patient_id,
                "clinic": clinic_name,
                "name": f.name,
                "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                "scan": img_rgb,
                "heatmap": overlay,
                "prob": prob,
            })

if st.session_state.history:
    total = len(st.session_state.history)
    referable_cnt = sum(1 for x in st.session_state.history if x["prob"] >= 0.5)
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Scans Screened", total)
    m2.metric("Referable DR Cases", referable_cnt)
    m3.metric("Normal / Non-Referable", total - referable_cnt)

    if st.button("🗑️ Clear Screening Log"):
        st.session_state.history = []
        st.rerun()

    for item in st.session_state.history:
        st.divider()
        is_ref = item["prob"] >= 0.5
        status_label = "REFERABLE DR — OPHTHALMOLOGIST REFERRAL" if is_ref else "NON-REFERABLE — ROUTINE ANNUAL CHECK"
        st.subheader(f"Patient {item['patient_id']} • {item['name']}")
        st.caption(f"Node: {item['clinic']} | Timestamp: {item['time']}")

        c1, c2 = st.columns(2)
        with c1:
            st.image(item["scan"], caption="1. Preprocessed Fundus Scan", use_container_width=True)
        with c2:
            st.image(item["heatmap"], caption="2. Grad-CAM Lesion Attention Map", use_container_width=True)

        st.write(f"**DR Severity Risk Score:** `{item['prob'] * 100:.1f}%`")
        st.progress(min(max(item["prob"], 0.0), 1.0))

        if is_ref:
            st.error(f"⚠️ **{status_label}** — Refer patient for dilated fundus exam and specialist grading.")
        else:
            st.success(f"✅ **{status_label}** — No sight-threatening DR detected; schedule 12-month follow-up.")

        report_txt = (
            f"OPTISIGHT AI — CLINICAL TRIAGE REPORT\n"
            f"=====================================\n"
            f"Patient ID : {item['patient_id']}\n"
            f"Clinic Node: {item['clinic']}\n"
            f"Scan File  : {item['name']}\n"
            f"Timestamp  : {item['time']}\n"
            f"Risk Score : {item['prob'] * 100:.1f}%\n"
            f"Triage     : {status_label}\n"
            f"Note       : AI screening aid only; confirm via licensed ophthalmologist.\n"
        )
        st.download_button(
            label="📄 Download Clinical Triage Report (.txt)",
            data=report_txt,
            file_name=f"OptiSight_{item['patient_id']}_{item['name']}.txt",
            mime="text/plain",
            key=f"dl_{item['key']}",
        )
else:
    st.info("👆 Enter a Patient ID above and upload one or more retinal fundus images to run live AI screening.")

