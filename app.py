# -*- coding: utf-8 -*-
"""SENTINEL - antarmuka Streamlit untuk detektor URL phishing.

Taruh file ini di folder hasil ekstrak sentinel_deploy.zip (sejajar dengan folder src/ dan models/), lalu:
    pip install -r requirements_inference.txt streamlit
    streamlit run app.py
"""
import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.inference import MAX_URL_LEN, SentinelDetector  # noqa: E402

st.set_page_config(page_title="SENTINEL - Detektor URL Phishing", page_icon="🛡️", layout="centered")


@st.cache_resource(show_spinner="Memuat model...")
def load_detector() -> SentinelDetector:
    return SentinelDetector()


try:
    det = load_detector()
except Exception as e:  # noqa: BLE001
    st.error(f"Model gagal dimuat: {e}")
    st.info("Pastikan app.py berada di folder hasil ekstrak sentinel_deploy.zip dan versi library sesuai "
            "requirements_inference.txt.")
    st.stop()

LEVEL_ICON = {"Rendah": "🟢", "Sedang": "🟠", "Tinggi": "🔴"}


def show_result(r: dict) -> None:
    if r["is_phishing"]:
        st.error(f"🚨 **PHISHING** — tingkat risiko: {r['risk_level']}")
    else:
        st.success("✅ **AMAN** menurut model (bukan jaminan)")
    c1, c2 = st.columns(2)
    c1.metric("Skor risiko model", f"{r['risk_percent']:.1f}%")
    c2.metric("Ambang keputusan", f"{r['threshold_percent']:.1f}%")
    st.progress(min(max(r["risk_percent"] / 100, 0.0), 1.0))

    st.subheader("Kenapa?")
    if r["reasons"]:
        for x in r["reasons"]:
            st.markdown(f"- {x['message']}")
    else:
        st.write("Tidak ada ciri mencurigakan yang menonjol pada fitur yang dianalisis.")

    for n in r["notes"]:
        st.caption(f"ℹ️ {n}")
    with st.expander("Detail fitur"):
        st.json(r["features"])


st.title("🛡️ SENTINEL")
st.caption("Detektor URL phishing berbasis machine learning")

tab1, tab2 = st.tabs(["Cek satu URL", "Cek banyak URL"])

with tab1:
    url = st.text_input("Masukkan URL", placeholder="https://contoh.com/login", max_chars=MAX_URL_LEN)
    if st.button("Periksa", type="primary", key="single"):
        try:
            show_result(det.predict(url))
        except ValueError as e:
            st.warning(f"Input tidak valid: {e}")
        except Exception as e:  # noqa: BLE001
            st.error(f"Terjadi kesalahan tak terduga: {e}")

with tab2:
    st.write("Satu URL per baris, atau unggah CSV yang punya kolom `url`.")
    text = st.text_area("Daftar URL", height=150, placeholder="https://www.google.com\nhttp://185.22.4.9/login.php")
    up = st.file_uploader("atau CSV", type=["csv"])
    if st.button("Periksa semua", type="primary", key="batch"):
        urls = [u.strip() for u in text.splitlines() if u.strip()]
        if up is not None:
            try:
                df_in = pd.read_csv(io.BytesIO(up.getvalue()))
                if "url" not in df_in.columns:
                    st.warning("CSV harus punya kolom `url`.")
                else:
                    urls += df_in["url"].dropna().astype(str).tolist()
            except Exception as e:  # noqa: BLE001
                st.warning(f"CSV tidak bisa dibaca: {e}")
        if not urls:
            st.warning("Belum ada URL.")
        else:
            urls = urls[:2000]  # batas wajar agar app tidak macet
            out = det.predict_batch(urls)
            st.dataframe(out)
            st.download_button("Unduh hasil (CSV)", out.to_csv(index=False).encode("utf-8"),
                               "hasil_sentinel.csv", "text/csv")

with st.sidebar:
    st.header("Info model")
    st.write(f"**Model:** {det.model_name}")
    st.write(f"**Skenario fitur:** {det.scenario}")
    m = det.metrics or {}
    if m:
        st.write(f"Recall (test): {m.get('Recall', float('nan')):.3f}")
        st.write(f"Precision (test): {m.get('Precision', float('nan')):.3f}")
    st.caption("Model hanya membaca pola teks URL. Bukan pengganti blocklist atau pemeriksaan reputasi domain. "
               "Skor adalah skor model, bukan probabilitas terkalibrasi.")
