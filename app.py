import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

FOLDER = Path(__file__).parent

st.set_page_config(page_title="Estimasi Harga Rumah", page_icon="🏠")


@st.cache_resource
def muat():
    model = joblib.load(FOLDER / "model_rumah.joblib")
    info = json.loads((FOLDER / "info_model.json").read_text())
    return model, info


model, info = muat()

st.title("🏠 Estimasi Harga Rumah")
st.write("Wilayah Tebet dan Jakarta Selatan")

label = {
    "LB": "Luas bangunan (m²)",
    "LT": "Luas tanah (m²)",
    "KT": "Jumlah kamar tidur",
    "KM": "Jumlah kamar mandi",
    "GRS": "Kapasitas garasi (mobil)",
}

masukan = {}
for kolom, teks in label.items():
    minimum, tengah, maksimum = info["rentang"][kolom]
    masukan[kolom] = st.number_input(teks, minimum, maksimum, tengah, step=1)

if st.button("Hitung estimasi", type="primary"):
    harga = model.predict(pd.DataFrame([masukan]))[0]
    rupiah = f"{harga:,.0f}".replace(",", ".")
    st.success(f"Perkiraan harga: Rp {rupiah}")

st.caption(
    f"Model: {info['model']} | R² data uji: {info['r2']:.2f} | "
    f"rata-rata selisih: Rp {info['mae'] / 1e9:.2f} miliar. "
    "Hasil hanya perkiraan."
)
