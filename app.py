import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

from chatbot import answer
from gradcam import overlay
from pdf_report import make_pdf
from skin_gate import embed

st.set_page_config(page_title="Medical Diagnosis Assistant",
                   page_icon="🏥", layout="wide")


@st.cache_resource
def load_models():
    xray = tf.keras.models.load_model("models/pneumonia_model.keras")
    symptom, names = joblib.load("models/symptom_model.joblib")
    skin = tf.keras.models.load_model("models/skin_model.keras")
    return xray, symptom, names, skin


xray_model, symptom_model, symptom_names, skin_model = load_models()
gate_mean, gate_thr = joblib.load("models/skin_gate.joblib")
xgate_mean, xgate_thr = joblib.load("models/xray_gate.joblib")
@st.cache_data(show_spinner=False)
def cached_xray_p(arr):
    return float(xray_model.predict(arr[None], verbose=0)[0][0])

@st.cache_data(show_spinner=False)
def cached_heat(arr):
    return overlay(xray_model, arr)

@st.cache_data(show_spinner=False)
def cached_skin(arr):
    sim = float(embed(skin_model, arr[None])[0] @ gate_mean)
    prob = float(skin_model.predict(arr[None], verbose=0)[0][0])
    return sim, prob

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');
.stApp, h1, h2, h3, h4, p, label, input, button, textarea {
    font-family: 'Poppins', sans-serif !important;
}
.stApp { background: linear-gradient(135deg, #fdf2ff 0%, #e0f2fe 50%, #ecfdf5 100%); }
.block-container { max-width: 100% !important; padding: 1.2rem 2.5rem 3rem; }

.hero {
    background: linear-gradient(120deg, #7c3aed, #2563eb, #06b6d4, #10b981);
    background-size: 300% 300%; animation: flow 10s ease infinite;
    border-radius: 24px; padding: 32px; text-align: center;
    box-shadow: 0 10px 30px rgba(37,99,235,0.3); margin-bottom: 18px;
}
.hero h1, .hero p { color: white !important; margin: 0; }
.hero p { opacity: 0.95; margin-top: 6px; }
@keyframes flow {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

.stat { border-radius: 18px; padding: 16px; text-align: center;
        box-shadow: 0 6px 16px rgba(0,0,0,0.15); }
.stat h2, .stat p { color: white !important; margin: 0; }
.stat h2 { font-size: 2rem; }

.note { background: #fff7ed; border-left: 6px solid #f97316; color: #9a3412;
        padding: 10px 16px; border-radius: 12px; margin: 14px 0; }

.stTabs [data-baseweb="tab-list"] {
    gap: 10px; background: rgba(255,255,255,0.7);
    padding: 8px; border-radius: 20px;
}
.stTabs [data-baseweb="tab"] {
    height: 48px; border-radius: 14px; padding: 0 24px;
    background: white; box-shadow: 0 2px 6px rgba(0,0,0,0.08);
}
.stTabs [data-baseweb="tab"] p { font-weight: 600; font-size: 1rem; }
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #7c3aed, #2563eb) !important;
}
.stTabs [aria-selected="true"] p { color: white !important; }
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] { display: none; }

.card { padding: 16px 20px; border-radius: 16px; margin: 14px 0 10px;
        box-shadow: 0 5px 14px rgba(0,0,0,0.15); }
.card h3, .card p { color: white !important; margin: 0; padding: 0; }
.symptom { background: linear-gradient(90deg, #6a5acd, #9b7bff); }
.xray { background: linear-gradient(90deg, #00838f, #26c6da); }
.skin { background: linear-gradient(90deg, #c2410c, #fb923c); }
.chat { background: linear-gradient(90deg, #047857, #34d399); }
.rep { background: linear-gradient(90deg, #be185d, #f472b6); }

.result { padding: 14px 18px; border-radius: 16px; font-weight: 600;
          margin: 10px 0; }
.ok { background: #dcfce7; color: #166534; }
.bad { background: #fee2e2; color: #991b1b; }
.warn { background: #fef3c7; color: #92400e; }

.stMultiSelect [data-baseweb="select"] > div {
    border: 2px solid #8a6ff0; border-radius: 14px; background: #f5f2ff;
}
[data-testid="stFileUploaderDropzone"] {
    border: 2px dashed #00a0b0; border-radius: 16px;
    background: #e6fafc; padding: 20px;
}
.stButton button, .stDownloadButton button {
    background: linear-gradient(90deg, #7c3aed, #2563eb);
    color: white; border: none; border-radius: 25px; padding: 8px 28px;
}
</style>
""", unsafe_allow_html=True)


def card(css, title, sub):
    st.markdown(f'<div class="card {css}"><h3>{title}</h3><p>{sub}</p></div>',
                unsafe_allow_html=True)


def box(text, kind):
    st.markdown(f'<div class="result {kind}">{text}</div>',
                unsafe_allow_html=True)


st.markdown('<div class="hero"><h1>🏥 Medical Diagnosis Assistant</h1>'
            '<p>AI-powered symptom checker · Chest X-ray · Skin lesion · '
            'Health chatbot</p></div>', unsafe_allow_html=True)



st.markdown('<div class="note">⚠️ Learning project only. '
            'Not a substitute for a doctor.</div>', unsafe_allow_html=True)

n1, n2 = st.columns([4, 1])
patient_name = n1.text_input("Patient name", placeholder="Patient name")
patient_age = n2.text_input("Age", placeholder="Age")

report = []
heat = None

tab_sym, tab_xray, tab_skin, tab_chat, tab_rep = st.tabs(
    ["🩺 Symptoms", "🫁 Chest X-ray", "🔬 Skin", "💬 Assistant", "📄 Report"])

# ---------------- Symptoms ----------------
with tab_sym:
    left, right = st.columns(2)
    with left:
        card("symptom", "🩺 Symptoms", "Choose at least 3 symptoms")
        chosen = st.multiselect(
            "Symptoms", symptom_names,
            format_func=lambda s: s.replace("_", " "),
            placeholder="Type or choose symptoms",
            label_visibility="collapsed")
    with right:
        if len(chosen) >= 3:
            row = [[1 if s in chosen else 0 for s in symptom_names]]
            probs = symptom_model.predict_proba(
                pd.DataFrame(row, columns=symptom_names))[0]
            report.append("Symptoms: " + ", ".join(chosen))
            card("symptom", "Possible conditions", "Top 3 matches")
            for i in np.argsort(probs)[::-1][:3]:
                st.markdown(f"**{symptom_model.classes_[i]}** · {probs[i]:.0%}")
                st.progress(float(probs[i]))
                report.append(f"{symptom_model.classes_[i]}: {probs[i]:.0%}")
        else:
            st.info("Pick 3 or more symptoms to see possible conditions.")

# ---------------- X-ray ----------------
with tab_xray:
    c1, c2, c3 = st.columns(3)
    with c1:
        card("xray", "🫁 Chest X-ray", "Upload a black and white chest X-ray image")
        file = st.file_uploader("Chest X-ray", type=["jpg", "jpeg", "png"],
                                label_visibility="collapsed", key="xray")
        st.warning(
            "📌 **Before uploading:**\n"
            "- Use a **black and white** (grayscale) chest X-ray\n"
            "- **Crop out borders**, hands and the background\n"
            "- Use a **digital scan**, not a photo of an X-ray film\n"
            "- Use a **JPG or PNG** file")
        if file:
            image = Image.open(file).convert("RGB")
            st.image(image, width=300, caption="Uploaded image")
    if file:
        arr = np.array(image.resize((224, 224), Image.BILINEAR),
                       dtype="float32")
        color_diff = (np.abs(arr[:, :, 0] - arr[:, :, 1]).mean()
                      + np.abs(arr[:, :, 1] - arr[:, :, 2]).mean())
        x_sim = float(embed(xray_model, arr[None])[0] @ xgate_mean)
        if color_diff > 12 or x_sim < xgate_thr:
            with c2:
                st.error("This does not look like a chest X-ray. Please upload a "
                         "black and white chest X-ray with no borders, hands or "
                         "background.")
        else:
            p = cached_xray_p(arr)
            THRESHOLD = 0.7
            label = "PNEUMONIA" if p > THRESHOLD else "NORMAL"
            result = f"X-ray result: {label} (pneumonia score {p:.0%})"
            report.append(result)
            heat = cached_heat(arr)
            with c2:
                st.image(heat, width=300,
                         caption="Heatmap: red areas influenced the result most")
            with c3:
                box(result, "bad" if label == "PNEUMONIA" else "ok")
                st.caption(f"Decision threshold: {THRESHOLD}")

# ---------------- Skin ----------------
with tab_skin:
    c1, c2 = st.columns(2)
    with c1:
        card("skin", "🔬 Skin Lesion", "Upload a clear close-up photo of one mole or spot")
        skin_file = st.file_uploader("Skin photo", type=["jpg", "jpeg", "png"],
                                     label_visibility="collapsed", key="skin")
        st.warning(
            "📌 **Before uploading:**\n"
            "- Use a **sharp, close-up** photo of **one** mole or spot\n"
            "- Use **good, even light** with no shadows or flash glare\n"
            "- **Crop out** clothes, hands and the background\n"
            "- Best results come from **dermoscopy-style** images, "
            "so ordinary phone photos may be rejected or less reliable\n"
            "- Use a **JPG or PNG** file")
        if skin_file:
            skin_img = Image.open(skin_file).convert("RGB")
            st.image(skin_img, width=300, caption="Uploaded image")
    if skin_file:
        skin_arr = np.array(skin_img.resize((224, 224), Image.BILINEAR),
                            dtype="float32")
        similarity, sp = cached_skin(skin_arr)
        with c2:
            if similarity < gate_thr:
                st.error("This does not look like a skin lesion image. Please upload "
                         "a clear close-up of one mole or spot, with no background.")
            else:

                SKIN_THRESHOLD = 0.3
                suspicious = sp > SKIN_THRESHOLD
                slabel = ("Suspicious, possible malignant lesion" if suspicious
                          else "Not flagged as suspicious")
                sresult = f"Skin result: {slabel} (malignant score {sp:.0%})"
                report.append(sresult)
                box(sresult, "bad" if suspicious else "ok")
                box("This cannot rule out skin cancer. See a dermatologist "
                    "about any mole that changes or worries you.", "warn")

# ---------------- Chat ----------------
with tab_chat:
    left, right = st.columns(2)
    with left:
        card("chat", "💬 Health Assistant", "Ask a general health question")
        q = st.text_input("Your question", key="chat_q",
                          placeholder="e.g. When should I worry about a fever?",
                          label_visibility="collapsed")
        if st.button("Ask", key="ask") and q.strip():
            with st.spinner("Thinking..."):
                st.session_state["chat_out"] = answer(q)
    with right:
        if "chat_out" in st.session_state:
            reply, sources = st.session_state["chat_out"]
            st.info(reply)
            if sources:
                st.caption("Based on: " + ", ".join(sources))
            st.caption("General information only, not medical advice.")
        else:
            st.info("Your answer will appear here.")

# ---------------- Report ----------------
with tab_rep:
    card("rep", "📄 Report", "Summary of everything analysed above")
    if report:
        for line in report:
            st.markdown("- " + line)
        pdf = make_pdf(patient_name, patient_age, report, heat)
        st.download_button("Download PDF report", pdf,
                           "report.pdf", "application/pdf")
    else:
        st.info("Use the other tabs first. Your results will be listed here.")