import os
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageEnhance

st.set_page_config(
    page_title="Deteksi Kematangan Buah Sawit",
    page_icon="🌴",
    layout="centered",
)

DEFAULT_CLASS_NAMES = ["Belum Masak", "Masak", "Terlalu Masak", "Kelas 4"]
IMG_SIZE = (224, 224)
MODEL_PATH = "sawit_model.keras"


@st.cache_resource
def load_sawit_model(path: str):
    if not os.path.exists(path):
        return None, f"File model '{path}' tidak ditemukan di folder {os.getcwd()}."
    try:
        model = tf.keras.models.load_model(path, compile=False, safe_mode=False)
        return model, None
    except Exception as exc:
        return None, f"Gagal memuat model: {exc}"


def enhance_image(image: Image.Image, brightness: float, contrast: float) -> Image.Image:
    out = image
    if abs(brightness - 1.0) > 1e-3:
        out = ImageEnhance.Brightness(out).enhance(brightness)
    if abs(contrast - 1.0) > 1e-3:
        out = ImageEnhance.Contrast(out).enhance(contrast)
    return out


def get_class_labels(num_classes: int, custom_names: list[str]) -> list[str]:
    if len(custom_names) == num_classes:
        return custom_names
    labels = list(custom_names[:num_classes])
    while len(labels) < num_classes:
        labels.append(f"Kelas {len(labels) + 1}")
    return labels


st.title("🌴 Klasifikasi Kematangan Buah Sawit")
st.caption("Tugas Besar Pengolahan Citra — Kelompok 4 (`sawit_model.keras`, akurasi validasi 96,38%)")

model, load_err = load_sawit_model(MODEL_PATH)
if load_err:
    st.error(load_err)
    st.stop()

output_shape = model.output_shape
num_outputs = int(output_shape[-1]) if output_shape and output_shape[-1] is not None else len(DEFAULT_CLASS_NAMES)

with st.sidebar:
    st.header("Pengaturan Uji")
    conf_threshold = st.slider("Batas minimum Top-1 (%)", 50, 95, 70, 5)
    margin_threshold = st.slider("Batas selisih Top-1 vs Top-2 (%)", 5, 50, 15, 5)
    brightness = st.slider("Kecerahan uji", 0.6, 1.4, 1.0, 0.05)
    contrast = st.slider("Kontras uji", 0.6, 1.4, 1.0, 0.05)
    st.divider()
    raw_classes = st.text_area(
        "Nama kelas (pisahkan dengan koma)",
        value=", ".join(DEFAULT_CLASS_NAMES[:num_outputs]) if num_outputs <= len(DEFAULT_CLASS_NAMES) else ", ".join(DEFAULT_CLASS_NAMES + [f"Kelas {i+1}" for i in range(len(DEFAULT_CLASS_NAMES), num_outputs)]),
        height=80,
    )
    custom_class_names = [c.strip() for c in raw_classes.split(",") if c.strip()]
    class_names = get_class_labels(num_outputs, custom_class_names)

    st.markdown("**Urutan Kelas Aktif:**\n" + "\n".join(f"{i+1}. {name}" for i, name in enumerate(class_names)))

uploaded_file = st.file_uploader(
    "Upload foto tandan buah sawit",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    raw_image = Image.open(uploaded_file).convert("RGB")
    tested_image = enhance_image(raw_image, brightness, contrast)

    col1, col2 = st.columns(2)
    with col1:
        st.image(raw_image, caption="Foto asli", use_container_width=True)
    with col2:
        st.image(tested_image, caption="Foto yang diuji", use_container_width=True)

    img_resized = tested_image.resize(IMG_SIZE)
    img_batch = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)

    with st.spinner("Menganalisis gambar..."):
        preds = np.asarray(model.predict(img_batch, verbose=0)[0], dtype=np.float32).reshape(-1)

    labels = get_class_labels(len(preds), class_names)
    if len(custom_class_names) != len(preds):
        st.info(
            f"Model mengeluarkan {len(preds)} kelas, sedangkan label yang kamu isi {len(custom_class_names)}. "
            "Label otomatis disesuaikan agar grafik tidak error."
        )

    sorted_idx = np.argsort(preds)[::-1]
    top1 = int(sorted_idx[0])
    top2 = int(sorted_idx[1]) if len(preds) > 1 else top1
    margin = float(preds[top1] - preds[top2]) * 100.0 if len(preds) > 1 else 100.0

    st.divider()
    if preds[top1] < (conf_threshold / 100.0) or (len(preds) > 1 and margin < margin_threshold):
        st.warning(
            f"Kurang tegas: kandidat terkuat **{labels[top1]}** ({preds[top1]*100:.2f}%), "
            f"dekat dengan **{labels[top2]}** ({preds[top2]*100:.2f}%). "
            "Coba foto dengan pencahayaan lebih rata atau atur kecerahan/kontras di sidebar."
        )
    else:
        st.success(f"Hasil Prediksi: **{labels[top1]}** ({preds[top1]*100:.2f}%)")

    if len(preds) > 1:
        st.write(f"Selisih Top-1 vs Top-2: **{margin:.2f}%**")

    df_chart = pd.DataFrame({
        "Kelas": labels,
        "Probabilitas (%)": [round(float(p) * 100.0, 2) for p in preds],
    })
    st.bar_chart(df_chart, x="Kelas", y="Probabilitas (%)")

    for name, prob in zip(labels, preds):
        st.progress(float(np.clip(prob, 0.0, 1.0)), text=f"{name}: {prob*100:.2f}%")