"""
SENTINEL - Aplikasi Streamlit detektor URL phishing.

Memakai paket deploy dari notebook training (sentinel_deploy.zip):
    src/inference.py, src/feature_extractor.py, src/tld_suffixes.json,
    models/sentinel_best.joblib (+ .sha256), data/processed/reference_stats.json

Jalankan:  streamlit run app.py
"""
from __future__ import annotations

import io
import sys
import warnings
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

st.set_page_config(page_title="SENTINEL - Detektor Phishing", page_icon="🛡️", layout="wide")

EXAMPLES = {
    "google.com": "https://www.google.com",
    "Tokopedia + query": "https://www.tokopedia.com/p/handphone?page=2&sort=1",
    "Login palsu BCA": "https://klikbca-verify-account.com/signin?id=88",
    "Host berupa IP": "http://185.22.4.9/login/verify.php",
    "Pemendek URL": "https://bit.ly/3xYzAbC",
    "Subdomain berlapis": "http://paypal.com.account-update.secure-login.example.xyz/confirm",
}
MAX_BATCH = 2000

# ---------------------------------------------------------------------------
# Memuat model
# ---------------------------------------------------------------------------
REQUIRED = [
    "src/inference.py", "src/feature_extractor.py", "src/tld_suffixes.json",
    "models/sentinel_best.joblib", "models/sentinel_best.joblib.sha256",
]


@st.cache_resource(show_spinner="Memuat model...")
def load_detector():
    from src.inference import SentinelDetector  # impor di sini agar error-nya bisa ditangkap
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        det = SentinelDetector()
    return det, [str(w.message) for w in caught]


missing = [f for f in REQUIRED if not (APP_DIR / f).exists()]
if missing:
    st.title("🛡️ SENTINEL")
    st.error("File model belum lengkap. Aplikasi memerlukan hasil training dari notebook.")
    st.markdown(
        "Jalankan seluruh notebook di Colab sampai sel terakhir (unduh `sentinel_deploy.zip`), "
        "lalu **ekstrak isinya ke folder yang sama dengan `app.py`**. File yang belum ada:"
    )
    st.code("\n".join(missing))
    st.stop()

try:
    detector, load_warnings = load_detector()
except Exception as e:  # noqa: BLE001
    st.title("🛡️ SENTINEL")
    st.error(f"Model gagal dimuat: {e}")
    st.caption("Penyebab umum: versi library berbeda dari saat training (lihat requirements_inference.txt) "
               "atau checksum model tidak cocok.")
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("🛡️ SENTINEL")
    st.caption("Klasifikasi URL phishing berbasis fitur string URL.")
    st.markdown(f"**Model:** {detector.model_name}  \n**Skenario:** `{detector.scenario}`  \n"
                f"**Ambang keputusan:** {detector.threshold * 100:.1f}%  \n**Jumlah fitur:** {len(detector.features)}")
    if detector.meta.get("deploy_ready") is False:
        st.warning("Model belum memenuhi kriteria kelayakan deploy:\n\n- "
                   + "\n- ".join(detector.meta.get("deploy_problems") or ["lihat deploy_readiness.json"]))
    else:
        st.success("Model memenuhi kriteria kelayakan.")
    for w in load_warnings:
        st.warning(w)
    st.divider()
    st.caption("⚠️ Model hanya menganalisis pola string URL, bukan isi halaman atau reputasi domain. "
               "Skor risiko adalah skor model, **bukan probabilitas terkalibrasi**. Jangan dijadikan "
               "satu-satunya penentu keputusan.")

st.title("🛡️ SENTINEL — Detektor URL Phishing")

tab_single, tab_batch, tab_model = st.tabs(["🔎 Cek satu URL", "📋 Cek banyak URL", "📊 Tentang model"])

# ---------------------------------------------------------------------------
# Tab 1: satu URL
# ---------------------------------------------------------------------------
LEVEL_ICON = {"Rendah": "🟢", "Sedang": "🟠", "Tinggi": "🔴"}

with tab_single:
    st.session_state.setdefault("url_input", "")
    st.write("Contoh cepat:")
    cols = st.columns(len(EXAMPLES))
    for col, (label, ex_url) in zip(cols, EXAMPLES.items()):
        if col.button(label):
            st.session_state["url_input"] = ex_url

    url = st.text_input("Masukkan URL", key="url_input", placeholder="https://contoh.com/halaman")
    go = st.button("Periksa", type="primary")

    if go:
        try:
            r = detector.predict(url, top_n=6)
        except ValueError as e:
            st.error(f"Input tidak valid: {e}")
        except Exception as e:  # noqa: BLE001
            st.error(f"Terjadi kesalahan saat memproses URL: {e}")
        else:
            if r["is_phishing"]:
                st.error(f"### 🚨 {r['status'].upper()} — risiko {r['risk_level']}")
            else:
                st.success(f"### ✅ {r['status'].upper()}")

            c1, c2, c3 = st.columns(3)
            c1.metric("Skor risiko model", f"{r['risk_percent']:.2f}%")
            c2.metric("Ambang keputusan", f"{r['threshold_percent']:.2f}%")
            c3.metric("Tingkat risiko", f"{LEVEL_ICON.get(r['risk_level'], '')} {r['risk_level']}")
            st.progress(min(max(r["risk_percent"] / 100, 0.0), 1.0))
            st.caption(f"Model: {r['model']}")

            st.subheader("Alasan utama")
            if r["reasons"]:
                for x in r["reasons"]:
                    st.markdown(f"- {x['message']}")
            else:
                st.write("Tidak ada ciri mencurigakan yang menonjol pada fitur yang diperiksa.")

            for n in r["notes"]:
                st.info(n)

            with st.expander("Lihat nilai fitur"):
                ref = detector.reference
                feat_df = pd.DataFrame({
                    "fitur": list(r["features"].keys()),
                    "nilai": list(r["features"].values()),
                    "median URL aman (referensi)": [ref.get(k) for k in r["features"]],
                })
                st.dataframe(feat_df, hide_index=True)

# ---------------------------------------------------------------------------
# Tab 2: banyak URL
# ---------------------------------------------------------------------------
with tab_batch:
    mode = st.radio("Sumber data", ["Tempel daftar URL", "Unggah CSV"], horizontal=True)
    urls: list = []
    if mode == "Tempel daftar URL":
        text = st.text_area("Satu URL per baris", height=180, placeholder="https://www.google.com\nhttp://185.22.4.9/login.php")
        urls = [ln.strip() for ln in text.splitlines() if ln.strip()]
    else:
        up = st.file_uploader("File CSV", type=["csv"])
        if up is not None:
            try:
                raw = pd.read_csv(up, keep_default_na=False)
            except Exception as e:  # noqa: BLE001
                st.error(f"CSV tidak dapat dibaca: {e}")
                raw = None
            if raw is not None and len(raw.columns):
                default = list(raw.columns).index("url") if "url" in raw.columns else 0
                col = st.selectbox("Kolom berisi URL", list(raw.columns), index=default)
                urls = raw[col].astype(str).tolist()

    if urls:
        st.caption(f"{len(urls)} URL siap diperiksa" + (f" (hanya {MAX_BATCH} pertama yang diproses)" if len(urls) > MAX_BATCH else ""))
    if st.button("Periksa semua", type="primary", disabled=not urls):
        urls = urls[:MAX_BATCH]
        rows, bar = [], st.progress(0.0, text="Memproses...")
        for i, u in enumerate(urls, 1):
            try:
                r = detector.predict(u)
                rows.append({"url": u, "status": r["status"], "risk_percent": r["risk_percent"],
                             "risk_level": r["risk_level"],
                             "alasan_utama": r["reasons"][0]["message"] if r["reasons"] else ""})
            except Exception as e:  # noqa: BLE001 - satu URL buruk tidak boleh menggagalkan batch
                rows.append({"url": u, "status": "Error", "risk_percent": None, "risk_level": "", "alasan_utama": str(e)})
            if i % 25 == 0 or i == len(urls):
                bar.progress(i / len(urls), text=f"Memproses {i}/{len(urls)}")
        bar.empty()
        st.session_state["batch_result"] = pd.DataFrame(rows)

    res = st.session_state.get("batch_result")
    if res is not None and len(res):
        n_ph, n_ok, n_err = (res.status == "Phishing").sum(), (res.status == "Aman").sum(), (res.status == "Error").sum()
        a, b, c = st.columns(3)
        a.metric("Phishing", int(n_ph))
        b.metric("Aman", int(n_ok))
        c.metric("Error", int(n_err))
        st.dataframe(res.sort_values("risk_percent", ascending=False, na_position="last"),
                     hide_index=True)
        buf = io.StringIO()
        res.to_csv(buf, index=False)
        st.download_button("⬇️ Unduh hasil (CSV)", buf.getvalue().encode("utf-8"), "hasil_sentinel.csv", "text/csv")

# ---------------------------------------------------------------------------
# Tab 3: tentang model
# ---------------------------------------------------------------------------
with tab_model:
    m = detector.metrics
    st.subheader("Metrik pada data test (dipisah per host)")
    if m:
        a, b, c, d = st.columns(4)
        a.metric("Accuracy", f"{m.get('Accuracy', float('nan')):.4f}")
        b.metric("Precision", f"{m.get('Precision', float('nan')):.4f}")
        c.metric("Recall", f"{m.get('Recall', float('nan')):.4f}")
        d.metric("ROC-AUC", f"{m.get('ROC_AUC', float('nan')):.4f}")
        cm = pd.DataFrame([[m.get("TN"), m.get("FP")], [m.get("FN"), m.get("TP")]],
                          index=["Aktual: AMAN", "Aktual: PHISHING"], columns=["Prediksi: AMAN", "Prediksi: PHISHING"])
        st.write("Confusion matrix (False Negative = phishing yang lolos):")
        st.dataframe(cm)
    else:
        st.write("Metrik tidak tersedia di bundle model.")

    st.subheader("Feature importance (10 teratas)")
    if detector.importance:
        imp = pd.Series(detector.importance).sort_values(ascending=False).head(10)[::-1]
        st.bar_chart(imp, horizontal=True)

    st.subheader("Detail")
    meta = detector.meta
    st.json({
        "dataset": meta.get("dataset"), "n_train": meta.get("n_train"), "n_val": meta.get("n_val"), "n_test": meta.get("n_test"),
        "aturan_threshold": meta.get("threshold_rule"), "versi_library": meta.get("versions"),
        "python_saat_training": meta.get("python"),
    }, expanded=False)

    st.subheader("Keterbatasan")
    st.markdown(
        "- Daftar suffix TLD berasal dari dataset, jadi TLD yang tidak ada di dataset dianggap tidak dikenal.\n"
        "- `.edu`/`.gov` cenderung dianggap aman karena komposisi dataset.\n"
        "- Model hanya melihat string URL, bukan isi halaman atau reputasi domain.\n"
        "- Dataset asli bias: URL phishing jauh lebih sering ber-HTTPS dan ber-query dibanding URL aman. "
        "Situs sah dengan HTTPS dan parameter panjang bisa dinilai terlalu berisiko (skenario `full`)."
    )
