import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import matplotlib.pyplot as plt

st.set_page_config(page_title="Heart Disease Prediction", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
PREPROCESS_PATH = MODEL_DIR / "preprocess.pkl"
MODEL_PATH = MODEL_DIR / "knn_model.pkl"

@st.cache_resource
def load_artifacts():
    preprocess = joblib.load(PREPROCESS_PATH)
    knn = joblib.load(MODEL_PATH)
    return preprocess, knn

preprocess, knn = load_artifacts()

st.title("Prediksi Penyakit Jantung (KNN)")
st.write("Masukkan data pasien, lalu klik **Prediksi**.")

with st.form("heart_form"):
    age = st.number_input("Usia", 1, 120, 50)
    sex = st.selectbox("Jenis kelamin", [0, 1], format_func=lambda x: "Perempuan" if x == 0 else "Laki-laki")
    cp = st.selectbox("Tipe nyeri dada (cp)", [0, 1, 2, 3])
    trestbps = st.number_input("Tekanan darah (trestbps)", 50, 250, 120)
    chol = st.number_input("Kolesterol (chol)", 50, 700, 200)
    fbs = st.selectbox("Gula darah puasa > 120 mg/dl (fbs)", [0, 1])
    restecg = st.selectbox("Hasil EKG istirahat (restecg)", [0, 1, 2])
    thalach = st.number_input("Detak jantung maksimum (thalach)", 50, 250, 150)
    exang = st.selectbox("Nyeri saat olahraga (exang)", [0, 1])
    oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0, step=0.1)
    slope = st.selectbox("Slope", [0, 1, 2])
    ca = st.selectbox("Jumlah pembuluh (ca)", [0, 1, 2, 3, 4])
    thal = st.selectbox("Thal", [0, 1, 2, 3])

    submit = st.form_submit_button("🔮 Prediksi")

# ======================
# FUNGSI VISUALISASI
# ======================
def plot_prob_bar(p0, p1):
    fig, ax = plt.subplots()
    ax.barh(["Tidak Sakit", "Sakit"], [p0, p1])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probabilitas")

    for i, v in enumerate([p0, p1]):
        ax.text(v + 0.01, i, f"{v:.2%}", va="center")

    st.pyplot(fig)

# ======================
# HASIL PREDIKSI
# ======================
if submit:
    X_new = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    # transform dulu
    X_ready = preprocess.transform(X_new)
    pred = int(knn.predict(X_ready)[0])

    proba = None
    if hasattr(knn, "predict_proba"):
        proba = knn.predict_proba(X_ready)[0]

    st.markdown("---")

    if pred == 1:
        st.error("⚠️ **RISIKO PENYAKIT JANTUNG TERDETEKSI (target=1)**")
    else:
        st.success("✅ **RISIKO PENYAKIT JANTUNG  AMAN (target=0)**")

    # ======================
    # VISUALISASI BAR
    # ======================
    if proba is not None:
        p0, p1 = float(proba[0]), float(proba[1])

        st.subheader("Visualisasi Probabilitas")
        plot_prob_bar(p0, p1)

        st.write(f"Probabilitas tidak sakit: **{p0:.2%}**")
        st.write(f"Probabilitas sakit: **{p1:.2%}**")
    else:
        st.info("Model KNN tidak mendukung `predict_proba()`")
