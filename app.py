import datetime
import sqlite3
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="OptiSight AI | Retinal Screening",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- 1. CONFIGURATION: KARACHI EYE HOSPITALS & DEMO LOGINS ---
HOSPITALS = [
    "LRBT Free Base Eye Hospital (Korangi, Karachi)",
    "Hashmanis Hospital (M.A. Jinnah Road / Clifton, Karachi)",
    "APWA Eye Hospital (Karimabad, Karachi)",
    "Jinnah Postgraduate Medical Centre (JPMC) — Eye Dept, Karachi",
    "Civil Hospital Karachi — Ophthalmology Ward",
    "Mobile Eye Screening Camp — Karachi",
]

CLINICIAN_USERS = {
    "doctor": "optisight2026",
    "admin": "admin123",
    "screener": "clinic2026",
}

DB_PATH = "optisight_records.db"

# --- 2. 30-DAY DATABASE HELPERS ---
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "CREATE TABLE IF NOT EXISTS screenings ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "scan_key TEXT UNIQUE, "
        "patient_id TEXT, "
        "hospital TEXT, "
        "clinician TEXT, "
        "file_name TEXT, "
        "risk_score REAL, "
        "triage_status TEXT, "
        "created_at TEXT)"
    )
    cutoff = (datetime.datetime.now() - datetime.timedelta(days=30)).strftime("%Y-%m-%d %H:%M:%S")
    c.execute("DELETE FROM screenings WHERE created_at < ?", (cutoff,))
    conn.commit()
    conn.close()

def save_screening(scan_key, patient_id, hospital, clinician, file_name, risk_score, triage_status):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute(
        "INSERT OR IGNORE INTO screenings "
        "(scan_key, patient_id, hospital, clinician, file_name, risk_score, triage_status, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (scan_key, patient_id, hospital, clinician, file_name, risk_score, triage_status, now_str),
    )
    conn.commit()
    conn.close()

def load_30day_history():
    conn = sqlite3.connect(DB_PATH)
    cutoff = (datetime.datetime.now() - datetime.timedelta(days=30)).strftime("%Y-%m-%d %H:%M:%S")
    df = pd.read_sql_query(
        "SELECT patient_id AS 'Patient ID', hospital AS 'Hospital', clinician AS 'Screened By', "
        "file_name AS 'Scan File', ROUND(risk_score * 100, 1) AS 'Risk (%)', "
        "triage_status AS 'Triage Result', created_at AS 'Date & Time' "
        "FROM screenings WHERE created_at >= ? ORDER BY created_at DESC",
        conn,
        params=(cutoff,),
    )
    conn.close()
    return df

def clear_all_history():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM screenings")
    conn.commit()
    conn.close()

init_db()

# --- 3. STYLING ---
st.markdown(
    "<style>"
    ".hero-box { background: linear-gradient(135deg, #0f4c81 0%, #008080 100%); "
    "padding: 1.4rem 1.6rem; border-radius: 14px; color: white; margin-bottom: 1.2rem; }"
    ".hero-box h1 { margin: 0; font-size: 1.75rem; color: white; }"
    ".hero-box p { margin: 0.35rem 0 0 0; opacity: 0.92; font-size: 0.95rem; }"
    "</style>"
    "<div class='hero-box'>"
    "<h1>👁️ OptiSight AI — Diabetic Retinopathy Triage</h1>"
    "<p>Cloud IoMT Screening Portal • MobileNetV2 Deep Learning + Grad-CAM Lesion Explainability</p>"
    "</div>",
    unsafe_allow_html=True,
)

# --- 4. SESSION STATE & LOGIN GATE ---
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""
if "selected_hospital" not in st.session_state:
    st.session_state.selected_hospital = HOSPITALS[0]
if "session_scans" not in st.session_state:
    st.session_state.session_scans = []

if not st.session_state.logged_in:
    st.subheader("🔐 Clinician Portal Login")
    with st.form("login_form"):
        username_input = st.text_input("Clinician Username", placeholder="e.g., doctor")
        password_input = st.text_input("Password", type="password", placeholder="Enter password")
        hospital_input = st.selectbox("Select Hospital / Screening Node", HOSPITALS)
        submitted = st.form_submit_button("Sign In to Screening Portal", use_container_width=True)

        if submitted:
            user_clean = username_input.strip().lower()
            if user_clean in CLINICIAN_USERS and CLINICIAN_USERS[user_clean] == password_input:
                st.session_state.logged_in = True
                st.session_state.username = user_clean
                st.session_state.selected_hospital = hospital_input
                st.rerun()
            else:
                st.error("❌ Invalid username or password. (Demo login: doctor / optisight2026)")

    st.info("ℹ️ Demo Credentials: Username `doctor` | Password `optisight2026`")
    st.stop()

# --- 5. TOP STATUS BAR ---
top_col1, top_col2 = st.columns([4, 1])
with top_col1:
    st.success(f"🩺 Logged in as {st.session_state.username} | Active Node: {st.session_state.selected_hospital}")
with top_col2:
    if st.button("🚪 Logout", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.session_scans = []
        st.rerun()

# --- 6. LOAD MODEL & GRAD-CAM ---
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("optisight_model.keras")

model = load_model()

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

# --- 7. MAIN TABS: LIVE SCREENING vs. 30-DAY HISTORY ---
tab_screen, tab_history = st.tabs(["🔬 Live Retinal Screening", "📅 30-Day Patient History"])

with tab_screen:
    with st.expander("🏥 Patient & Hospital Details", expanded=True):
        col_a, col_b = st.columns(2)
        with col_a:
            patient_id = st.text_input("Patient ID / MR#", value="PT-001")
        with col_b:
            default_idx = HOSPITALS.index(st.session_state.selected_hospital)
            clinic_name = st.selectbox("Hospital / Screening Node", HOSPITALS, index=default_idx)
            st.session_state.selected_hospital = clinic_name

    uploaded_files = st.file_uploader(
        "📤 Upload Fundus Scan(s) (PNG / JPG)",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        seen_keys = {item["key"] for item in st.session_state.session_scans}
        for f in uploaded_files:
            key = f"{patient_id}_{clinic_name}_{f.name}"
            if key not in seen_keys:
                img_rgb = np.array(Image.open(f).convert("RGB").resize((224, 224)))
                inp = np.expand_dims(img_rgb.astype("float32") / 255.0, axis=0)
                prob = float(model.predict(inp, verbose=0)[0][0])
                overlay = make_gradcam(inp)
                is_ref = prob >= 0.5
                status_short = "Referable DR" if is_ref else "Non-Referable"
                now_display = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

                save_screening(key, patient_id, clinic_name, st.session_state.username, f.name, prob, status_short)

                st.session_state.session_scans.insert(0, {
                    "key": key,
                    "patient_id": patient_id,
                    "clinic": clinic_name,
                    "name": f.name,
                    "time": now_display,
                    "scan": img_rgb,
                    "heatmap": overlay,
                    "prob": prob,
                })

    if st.session_state.session_scans:
        total = len(st.session_state.session_scans)
        referable_cnt = sum(1 for x in st.session_state.session_scans if x["prob"] >= 0.5)
        m1, m2, m3 = st.columns(3)
        m1.metric("Session Scans Screened", total)
        m2.metric("Referable DR Cases", referable_cnt)
        m3.metric("Normal / Non-Referable", total - referable_cnt)

        for item in st.session_state.session_scans:
            st.divider()
            is_ref = item["prob"] >= 0.5
            status_label = "REFERABLE DR — OPHTHALMOLOGIST REFERRAL" if is_ref else "NON-REFERABLE — ROUTINE ANNUAL CHECK"
            st.subheader(f"Patient {item['patient_id']} • {item['name']}")
            st.caption(f"Hospital: {item['clinic']} | Timestamp: {item['time']}")

            c1, c2 = st.columns(2)
            with c1:
                st.image(item["scan"], caption="1. Preprocessed Fundus Scan", use_container_width=True)
            with c2:
                st.image(item["heatmap"], caption="2. Grad-CAM Lesion Attention Map", use_container_width=True)

            st.write(f"DR Severity Risk Score: `{item['prob'] * 100:.1f}%`")
            st.progress(min(max(item["prob"], 0.0), 1.0))

                       if is_ref:
                st.error(f"{status_label} — Refer patient for dilated fundus exam and specialist grading.")
            else:
                st.success(f"{status_label} — No sight-threatening DR detected; schedule 12-month follow-up.")

            report_txt = (
                f"OPTISIGHT AI — CLINICAL TRIAGE REPORT\n"
                f"=====================================\n"
                f"Patient ID : {item['patient_id']}\n"
                f"Hospital   : {item['clinic']}\n"
                f"Clinician  : {st.session_state.username}\n"
                f"Scan File  : {item['name']}\n"
                f"Timestamp  : {item['time']}\n"
                f"Risk Score : {item['prob'] * 100:.1f}%\n"
                f"Triage     : {status_label}\n"
                f"Note       : AI screening aid only; confirm via licensed ophthalmologist.\n"
            )
            st.download_button(
                label="Download Clinical Triage Report (.txt)",
                data=report_txt,
                file_name=f"OptiSight_{item['patient_id']}_{item['name']}.txt",
                mime="text/plain",
                key=f"dl_{item['key']}",
            )
    else:
        st.info("Enter a Patient ID, confirm your hospital from the dropdown, and upload fundus images to run screening.")

with tab_history:
    st.subheader("Saved Patient Screenings (Last 30 Days)")
    st.caption("Records are automatically retained for 30 days and purged once expired.")

    history_df = load_30day_history()
    if not history_df.empty:
        filter_hosp = st.selectbox("Filter by Hospital", ["All Hospitals"] + HOSPITALS)
        if filter_hosp != "All Hospitals":
            history_df = history_df[history_df["Hospital"] == filter_hosp]

        st.dataframe(history_df, use_container_width=True, hide_index=True)

        col_exp, col_clr = st.columns(2)
        with col_exp:
            csv_data = history_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Export 30-Day History (.csv)",
                data=csv_data,
                file_name=f"OptiSight_30Day_History_{datetime.date.today()}.csv",
                mime="text/csv",
            )
        with col_clr:
            if st.button("Clear All Saved History"):
                clear_all_history()
                st.rerun()
    else:
        st.info("No screening records found in the last 30 days. Screened patients will appear here automatically.")


