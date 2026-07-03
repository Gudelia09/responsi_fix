"""
Aplikasi Streamlit: Pelatihan Model Klasifikasi Iris (SVC)
=============================================================
Alur kerja aplikasi ini step-by-step:
1. Load & preview dataset
2. Eksplorasi data (EDA) singkat
3. Preprocessing (encode label, scaling)
4. Split data train/test
5. Latih model SVC baru (parameter bisa diatur di sidebar)
6. Evaluasi model (akurasi, confusion matrix, classification report)
7. Bandingkan dengan model pkl yang sudah ada (iris_svc_model.pkl)
8. Simpan/download model hasil pelatihan
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import io
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

# -------------------------------------------------------------------
# KONFIGURASI HALAMAN
# -------------------------------------------------------------------
st.set_page_config(
    page_title="Pelatihan Model Iris - SVC",
    page_icon="🌸",
    layout="wide",
)

st.title("🌸 Pelatihan Model Klasifikasi Iris (SVC)")
st.caption(
    "Aplikasi ini menampilkan langkah demi langkah proses pelatihan model "
    "Support Vector Classifier (SVC) pada dataset Iris."
)

COLUMN_NAMES = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]

# -------------------------------------------------------------------
# LANGKAH 1: LOAD DATA
# -------------------------------------------------------------------
st.header("1️⃣ Load Dataset")

uploaded_file = st.file_uploader(
    "Upload file iris_data.csv (opsional, jika tidak diupload akan memakai file bawaan)",
    type=["csv"],
)

@st.cache_data
def load_data(file) -> pd.DataFrame:
    # Dataset tidak memiliki header, jadi kita beri nama kolom secara manual
    df = pd.read_csv(file, header=None, names=COLUMN_NAMES)
    return df

if uploaded_file is not None:
    df = load_data(uploaded_file)
    st.success("Dataset berhasil dimuat dari file yang diupload.")
else:
    df = load_data("iris_data.csv")
    st.info("Menggunakan dataset bawaan: iris_data.csv")

with st.expander("Lihat preview dataset", expanded=True):
    st.dataframe(df.head(10), use_container_width=True)
    col1, col2, col3 = st.columns(3)
    col1.metric("Jumlah baris", df.shape[0])
    col2.metric("Jumlah kolom", df.shape[1])
    col3.metric("Jumlah kelas", df["species"].nunique())

# -------------------------------------------------------------------
# LANGKAH 2: EKSPLORASI DATA SINGKAT (EDA)
# -------------------------------------------------------------------
st.header("2️⃣ Eksplorasi Data (EDA)")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Distribusi Kelas")
    fig, ax = plt.subplots()
    df["species"].value_counts().plot(kind="bar", ax=ax, color="#4C72B0")
    ax.set_xlabel("Spesies")
    ax.set_ylabel("Jumlah")
    st.pyplot(fig)

with col2:
    st.subheader("Statistik Deskriptif")
    st.dataframe(df.describe(), use_container_width=True)

with st.expander("Lihat heatmap korelasi antar fitur"):
    fig2, ax2 = plt.subplots()
    sns.heatmap(df.drop(columns="species").corr(), annot=True, cmap="coolwarm", ax=ax2)
    st.pyplot(fig2)

# -------------------------------------------------------------------
# LANGKAH 3: PREPROCESSING
# -------------------------------------------------------------------
st.header("3️⃣ Preprocessing")

st.markdown(
    """
    Tahapan preprocessing yang dilakukan:
    - **Label Encoding**: mengubah kolom `species` (teks) menjadi angka (0, 1, 2)
    - **Feature Scaling**: menstandarisasi fitur numerik dengan `StandardScaler`
      (mean = 0, std = 1) agar SVC bekerja optimal
    """
)

X = df.drop(columns="species")
y_raw = df["species"]

le = LabelEncoder()
y = le.fit_transform(y_raw)

label_mapping = {int(i): label for i, label in enumerate(le.classes_)}
st.write("**Mapping label:**", label_mapping)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

col1, col2 = st.columns(2)
with col1:
    st.write("Data sebelum scaling (5 baris pertama):")
    st.dataframe(X.head(), use_container_width=True)
with col2:
    st.write("Data setelah scaling (5 baris pertama):")
    st.dataframe(
        pd.DataFrame(X_scaled, columns=X.columns).head(), use_container_width=True
    )

# -------------------------------------------------------------------
# LANGKAH 4: SPLIT DATA
# -------------------------------------------------------------------
st.header("4️⃣ Split Data Train/Test")

test_size = st.slider("Proporsi data test", min_value=0.1, max_value=0.5, value=0.2, step=0.05)
random_state = st.number_input("Random state", min_value=0, value=42, step=1)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=test_size, random_state=int(random_state), stratify=y
)

col1, col2 = st.columns(2)
col1.metric("Jumlah data train", X_train.shape[0])
col2.metric("Jumlah data test", X_test.shape[0])

# -------------------------------------------------------------------
# LANGKAH 5: LATIH MODEL SVC (parameter di sidebar)
# -------------------------------------------------------------------
st.header("5️⃣ Latih Model SVC Baru")

st.sidebar.header("⚙️ Parameter Model SVC")
kernel = st.sidebar.selectbox("Kernel", ["rbf", "linear", "poly", "sigmoid"], index=0)
C_value = st.sidebar.slider("C (regularisasi)", 0.01, 10.0, 1.0, step=0.01)
gamma = st.sidebar.selectbox("Gamma", ["scale", "auto"], index=0)
probability = st.sidebar.checkbox("Aktifkan probability=True", value=True)

train_button = st.button("🚀 Latih Model", type="primary")

if "trained_model" not in st.session_state:
    st.session_state.trained_model = None

if train_button:
    with st.spinner("Melatih model..."):
        model = SVC(
            kernel=kernel,
            C=C_value,
            gamma=gamma,
            probability=probability,
            random_state=int(random_state),
        )
        model.fit(X_train, y_train)
        st.session_state.trained_model = model
    st.success("Model berhasil dilatih!")

# -------------------------------------------------------------------
# LANGKAH 6: EVALUASI MODEL
# -------------------------------------------------------------------
st.header("6️⃣ Evaluasi Model")

if st.session_state.trained_model is not None:
    model = st.session_state.trained_model
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    st.metric("Akurasi pada data test", f"{acc * 100:.2f}%")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig3, ax3 = plt.subplots()
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_, ax=ax3
        )
        ax3.set_xlabel("Prediksi")
        ax3.set_ylabel("Aktual")
        st.pyplot(fig3)

    with col2:
        st.subheader("Classification Report")
        report = classification_report(
            y_test, y_pred, target_names=le.classes_, output_dict=True
        )
        st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)
else:
    st.info("Klik tombol **Latih Model** di atas untuk melihat hasil evaluasi.")

# -------------------------------------------------------------------
# LANGKAH 7: BANDINGKAN DENGAN MODEL PKL YANG SUDAH ADA
# -------------------------------------------------------------------
st.header("7️⃣ Bandingkan dengan Model Tersimpan (iris_svc_model.pkl)")

st.markdown(
    """
    Model `iris_svc_model.pkl` yang diupload sebelumnya disimpan menggunakan
    `joblib`, bukan modul `pickle` bawaan Python — jadi wajib dibuka dengan
    `joblib.load()`, kalau tidak akan muncul error `UnpicklingError`.
    """
)

uploaded_model = st.file_uploader(
    "Upload file iris_svc_model.pkl (opsional, jika tidak diupload akan memakai file bawaan)",
    type=["pkl"],
)

@st.cache_resource
def load_existing_model(file):
    return joblib.load(file)

try:
    if uploaded_model is not None:
        existing_model = load_existing_model(uploaded_model)
    else:
        existing_model = load_existing_model("iris_svc_model.pkl")

    st.success(f"Model berhasil dimuat: {type(existing_model).__name__}")
    st.code(str(existing_model), language="python")

    if st.session_state.trained_model is not None:
        y_pred_existing = existing_model.predict(X_test)
        acc_existing = accuracy_score(y_test, y_pred_existing)

        col1, col2 = st.columns(2)
        col1.metric("Akurasi model baru (hasil pelatihan)", f"{acc * 100:.2f}%")
        col2.metric("Akurasi model tersimpan (pkl)", f"{acc_existing * 100:.2f}%")
    else:
        st.info("Latih model baru terlebih dahulu (Langkah 5) untuk membandingkan akurasi.")

except Exception as e:
    st.error(f"Gagal memuat model: {e}")

# -------------------------------------------------------------------
# LANGKAH 8: SIMPAN / DOWNLOAD MODEL HASIL PELATIHAN
# -------------------------------------------------------------------
st.header("8️⃣ Simpan Model Hasil Pelatihan")

if st.session_state.trained_model is not None:
    buffer = io.BytesIO()
    joblib.dump(st.session_state.trained_model, buffer)
    buffer.seek(0)

    st.download_button(
        label="💾 Download Model (.pkl)",
        data=buffer,
        file_name="iris_svc_model_new.pkl",
        mime="application/octet-stream",
    )
else:
    st.info("Latih model terlebih dahulu untuk bisa mendownloadnya.")

# -------------------------------------------------------------------
# LANGKAH 9 (BONUS): PREDIKSI DATA BARU
# -------------------------------------------------------------------
st.header("9️⃣ Coba Prediksi Data Baru")

if st.session_state.trained_model is not None:
    c1, c2, c3, c4 = st.columns(4)
    sl = c1.number_input("Sepal Length", value=5.1, step=0.1)
    sw = c2.number_input("Sepal Width", value=3.5, step=0.1)
    pl = c3.number_input("Petal Length", value=1.4, step=0.1)
    pw = c4.number_input("Petal Width", value=0.2, step=0.1)

    if st.button("Prediksi"):
        input_data = scaler.transform([[sl, sw, pl, pw]])
        pred = st.session_state.trained_model.predict(input_data)[0]
        pred_label = le.inverse_transform([pred])[0]
        st.success(f"Hasil prediksi spesies: **{pred_label}**")
else:
    st.info("Latih model terlebih dahulu untuk mencoba fitur prediksi ini.")