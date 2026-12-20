from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.data_utils import FIG_DIR, ID_COL, MODEL_DIR, REPORT_DIR, TARGET_COL

BEST_MODEL_PATH = MODEL_DIR / "best_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
BASELINE_CSV = REPORT_DIR / "baseline_cv_results.csv"
TUNING_CSV = REPORT_DIR / "tuning_cv_results.csv"
TEST_METRICS_JSON = REPORT_DIR / "test_metrics.json"

REQUIRED_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

YES_NO_MAP = {"No": "Hayır", "Yes": "Evet"}
INTERNET_ADDON_MAP = {"No": "Hayır", "Yes": "Evet", "No internet service": "İnternet hizmeti yok"}

TR_MAPS = {
    "gender": {"Female": "Kadın", "Male": "Erkek"},
    "Partner": YES_NO_MAP,
    "Dependents": YES_NO_MAP,
    "PhoneService": YES_NO_MAP,
    "MultipleLines": {"No": "Hayır", "Yes": "Evet", "No phone service": "Telefon hizmeti yok"},
    "InternetService": {"DSL": "DSL", "Fiber optic": "Fiber optik", "No": "İnternet yok"},
    "OnlineSecurity": INTERNET_ADDON_MAP,
    "OnlineBackup": INTERNET_ADDON_MAP,
    "DeviceProtection": INTERNET_ADDON_MAP,
    "TechSupport": INTERNET_ADDON_MAP,
    "StreamingTV": INTERNET_ADDON_MAP,
    "StreamingMovies": INTERNET_ADDON_MAP,
    "Contract": {
        "Month-to-month": "Aylık (Month-to-month)",
        "One year": "1 Yıllık (One year)",
        "Two year": "2 Yıllık (Two year)",
    },
    "PaperlessBilling": YES_NO_MAP,
    "PaymentMethod": {
        "Electronic check": "Elektronik çek (Electronic check)",
        "Mailed check": "Posta çeki (Mailed check)",
        "Bank transfer (automatic)": "Otomatik banka transferi",
        "Credit card (automatic)": "Otomatik kredi kartı",
    },
}


def fmt(col: str):
    mapping = TR_MAPS[col]
    return lambda val: mapping.get(val, str(val))


@st.cache_resource
def load_model_and_metadata() -> tuple[object, dict[str, object]]:
    model = joblib.load(BEST_MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


@st.cache_data
def load_csv_if_exists(path_str: str) -> pd.DataFrame | None:
    path = Path(path_str)
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data
def load_json_if_exists(path_str: str) -> dict[str, object] | None:
    path = Path(path_str)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def risk_notes(row: dict[str, object]) -> tuple[list[str], list[str]]:
    risks: list[str] = []
    protects: list[str] = []

    if row["Contract"] == "Month-to-month":
        risks.append("Aylık sözleşme (veri setinde en yüksek churn grubu)")
    elif row["Contract"] == "Two year":
        protects.append("2 yıllık uzun dönem sözleşme")
    else:
        protects.append("1 yıllık sözleşme")

    if int(row["tenure"]) <= 12:
        risks.append(f"Kısa abonelik süresi ({row['tenure']} ay)")
    elif int(row["tenure"]) >= 36:
        protects.append(f"Uzun müşteri sadakati ({row['tenure']} ay)")

    if row["InternetService"] == "Fiber optic":
        risks.append("Fiber optik hizmet (yüksek aylık ücret segmenti)")
    elif row["InternetService"] == "No":
        protects.append("Yalnızca telefon paketi (düşük churn segmenti)")

    if row["PaymentMethod"] == "Electronic check":
        risks.append("Elektronik çek ile ödeme")
    elif "automatic" in str(row["PaymentMethod"]):
        protects.append("Otomatik ödeme talimatı")

    if row["InternetService"] != "No":
        if row["OnlineSecurity"] == "No":
            risks.append("Çevrim içi güvenlik hizmeti yok")
        elif row["OnlineSecurity"] == "Yes":
            protects.append("Çevrim içi güvenlik hizmeti aktif")

        if row["TechSupport"] == "No":
            risks.append("Teknik destek paketi yok")
        elif row["TechSupport"] == "Yes":
            protects.append("Teknik destek paketi aktif")

    return risks, protects


def main() -> None:
    st.set_page_config(page_title="Telco Churn Tahmini", page_icon="📉", layout="wide")
    st.title("Telco Müşteri Kaybı (Churn) Tahmin Sistemi")
    st.caption("Uçtan uca makine öğrenmesi pipeline'ı ile canlı ayrılma olasılığı tahmini ve model analitiği.")

    if not BEST_MODEL_PATH.exists() or not METADATA_PATH.exists():
        st.error("Model dosyaları bulunamadı. Önce `python -m src.tune` ve `python -m src.evaluate` çalıştırın.")
        st.stop()

    model, meta = load_model_and_metadata()
    default_th = float(meta.get("decision_threshold", 0.35))

    with st.sidebar:
        st.header("Model Bilgileri")
        st.write(f"**Model:** {meta.get('best_model_name', '-')}")
        st.write(f"**Arama:** {meta.get('search_method', '-')}")
        if "cv_roc_auc_mean" in meta:
            st.write(f"**CV ROC-AUC:** {float(meta['cv_roc_auc_mean']):.4f}")
        if "test_roc_auc" in meta:
            st.write(f"**Test ROC-AUC:** {float(meta['test_roc_auc']):.4f}")
        if "test_pr_auc" in meta:
            st.write(f"**Test PR-AUC:** {float(meta['test_pr_auc']):.4f}")

        st.divider()
        st.subheader("Karar Eşiği (Threshold)")
        threshold = st.slider(
            "Ayrılma (Yes) karar eşiği",
            min_value=0.10,
            max_value=0.85,
            value=default_th,
            step=0.01,
            help="Eğitim OOF verisinde F1 skorunu maksimize eden varsayılan eşik seçilidir.",
        )
        st.caption(
            f"OOF-optimal F1 eşiği: **{default_th:.2f}**. "
            "Eşiği düşürmek daha çok churn müşterisi yakalar (Recall ↑), yanlış alarmı artırır (Precision ↓)."
        )

    tab_single, tab_batch, tab_perf = st.tabs(
        ["Tekil Müşteri Tahmini", "Toplu CSV Tahmini", "Model Performansı ve Grafikler"]
    )

    with tab_single:
        st.subheader("Müşteri Profili")
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Demografik Bilgiler**")
            gender = st.selectbox("Cinsiyet", ["Female", "Male"], format_func=fmt("gender"))
            senior_label = st.selectbox("65 Yaş Üzeri (SeniorCitizen)", [0, 1], format_func=lambda v: "Evet" if v == 1 else "Hayır")
            partner = st.selectbox("Eş / Partner", ["No", "Yes"], format_func=fmt("Partner"))
            dependents = st.selectbox("Bakmakla Yükümlü Olduğu Kişi", ["No", "Yes"], format_func=fmt("Dependents"))

            st.markdown("**Fatura ve Sözleşme**")
            contract = st.selectbox(
                "Sözleşme Tipi",
                ["Month-to-month", "One year", "Two year"],
                format_func=fmt("Contract"),
            )
            paperless = st.selectbox("Kağıtsız Fatura", ["Yes", "No"], format_func=fmt("PaperlessBilling"))
            payment = st.selectbox(
                "Ödeme Yöntemi",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                format_func=fmt("PaymentMethod"),
            )

        with c2:
            st.markdown("**Abonelik ve Ücretler**")
            tenure = st.slider("Abonelik Süresi (Ay)", min_value=0, max_value=72, value=12)
            monthly = st.number_input("Aylık Ücret ($)", min_value=18.0, max_value=125.0, value=75.0, step=0.5)
            auto_total = st.checkbox("Toplam ücreti otomatik hesapla (süre × aylık ücret)", value=True)
            if auto_total:
                total_charges: float = np.nan if tenure == 0 else round(float(tenure * monthly), 2)
                if tenure == 0:
                    st.info("`tenure = 0` için TotalCharges boş (`NaN`) gönderilir; pipeline içi medyan imputer doldurur.")
                else:
                    st.write(f"Hesaplanan Toplam Ücret: **${total_charges:,.2f}**")
            else:
                total_charges = float(
                    st.number_input("Toplam Ücret ($)", min_value=0.0, max_value=10000.0, value=round(tenure * monthly, 2), step=10.0)
                )

            st.markdown("**Telefon Hizmeti**")
            phone = st.selectbox("Telefon Hizmeti", ["Yes", "No"], format_func=fmt("PhoneService"))
            if phone == "No":
                multiple = "No phone service"
                st.selectbox("Çoklu Hat", ["No phone service"], format_func=fmt("MultipleLines"), disabled=True)
            else:
                multiple = st.selectbox("Çoklu Hat", ["No", "Yes"], format_func=fmt("MultipleLines"))

        with c3:
            st.markdown("**İnternet ve Ek Hizmetler**")
            internet = st.selectbox("İnternet Hizmeti", ["Fiber optic", "DSL", "No"], format_func=fmt("InternetService"))
            no_net = internet == "No"

            def addon_select(label: str, col: str) -> str:
                if no_net:
                    st.selectbox(label, ["No internet service"], format_func=fmt(col), disabled=True, key=f"dis_{col}")
                    return "No internet service"
                return st.selectbox(label, ["No", "Yes"], format_func=fmt(col), key=f"sel_{col}")

            online_sec = addon_select("Çevrim İçi Güvenlik", "OnlineSecurity")
            online_bkp = addon_select("Çevrim İçi Yedekleme", "OnlineBackup")
            device_prot = addon_select("Cihaz Koruma", "DeviceProtection")
            tech_sup = addon_select("Teknik Destek", "TechSupport")
            stream_tv = addon_select("Streaming TV", "StreamingTV")
            stream_mov = addon_select("Streaming Film", "StreamingMovies")

        if st.button("Churn Riskini Tahmin Et", type="primary"):
            row_dict = {
                "gender": gender,
                "SeniorCitizen": int(senior_label),
                "Partner": partner,
                "Dependents": dependents,
                "tenure": int(tenure),
                "PhoneService": phone,
                "MultipleLines": multiple,
                "InternetService": internet,
                "OnlineSecurity": online_sec,
                "OnlineBackup": online_bkp,
                "DeviceProtection": device_prot,
                "TechSupport": tech_sup,
                "StreamingTV": stream_tv,
                "StreamingMovies": stream_mov,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment,
                "MonthlyCharges": float(monthly),
                "TotalCharges": total_charges,
            }
            input_df = pd.DataFrame([row_dict])[REQUIRED_COLS]
            prob = float(model.predict_proba(input_df)[0, 1])
            pred = int(prob >= threshold)

            if prob >= 0.60:
                segment = "Yüksek Risk"
            elif prob >= threshold:
                segment = "Orta Risk"
            else:
                segment = "Düşük Risk"

            st.divider()
            m1, m2, m3 = st.columns(3)
            m1.metric("Ayrılma Olasılığı", f"%{prob * 100:.1f}")
            m2.metric("Risk Segmenti", segment)
            m3.metric(f"Karar (Eşik: {threshold:.2f})", "Churn (Yes)" if pred == 1 else "Kalıcı (No)")
            st.progress(min(max(prob, 0.0), 1.0))

            if pred == 1:
                st.warning("Müşteri seçili karar eşiğinin üzerinde; elde tutma kampanyası veya sözleşme yenileme teklifi önerilir.")
            else:
                st.success("Müşteri seçili karar eşiğinin altında; mevcut hizmet memnuniyetinin korunması yeterlidir.")

            risks, protects = risk_notes(row_dict)
            fc1, fc2 = st.columns(2)
            with fc1:
                st.markdown("**Öne Çıkan Risk Faktörleri**")
                if risks:
                    for item in risks:
                        st.write(f"- {item}")
                else:
                    st.write("- Belirgin yüksek risk sinyali yok.")
            with fc2:
                st.markdown("**Koruyucu Faktörler**")
                if protects:
                    for item in protects:
                        st.write(f"- {item}")
                else:
                    st.write("- Belirgin koruyucu faktör yok.")

            with st.expander("Modele gönderilen ham girdi satırını görüntüle"):
                st.dataframe(input_df, hide_index=True)

    with tab_batch:
        st.subheader("Toplu CSV ile Churn Skorlama")
        st.write(
            "19 öznitelik sütununu içeren herhangi bir CSV yükleyebilirsiniz "
            "(ham Kaggle dosyası dahil: `customerID`, `Churn` ve boş `TotalCharges` otomatik işlenir)."
        )
        uploaded = st.file_uploader("CSV dosyası seçin", type=["csv"])
        if uploaded is not None:
            batch_raw = pd.read_csv(uploaded)
            missing = [c for c in REQUIRED_COLS if c not in batch_raw.columns]
            if missing:
                st.error(f"Eksik zorunlu sütunlar: {', '.join(missing)}")
            else:
                features = batch_raw[REQUIRED_COLS].copy()
                features["TotalCharges"] = pd.to_numeric(
                    features["TotalCharges"].astype(str).str.strip(), errors="coerce"
                )
                probs = model.predict_proba(features)[:, 1]
                preds = (probs >= threshold).astype(int)

                out = batch_raw.copy()
                out["churn_probability"] = np.round(probs, 4)
                out["predicted_churn"] = np.where(preds == 1, "Yes", "No")

                b1, b2, b3 = st.columns(3)
                b1.metric("Toplam Müşteri", f"{len(out):,}")
                b2.metric(f"Riskli İşaretlenen (≥ {threshold:.2f})", f"{int(preds.sum()):,} (%{preds.mean() * 100:.1f})")
                b3.metric("Ortalama Olasılık", f"%{probs.mean() * 100:.1f}")

                show_cols = [c for c in [ID_COL, "Contract", "tenure", "MonthlyCharges", TARGET_COL] if c in out.columns]
                show_cols += ["churn_probability", "predicted_churn"]
                st.markdown("**En Yüksek Riskli İlk 15 Müşteri**")
                st.dataframe(
                    out[show_cols].sort_values("churn_probability", ascending=False).head(15),
                    hide_index=True,
                )

                csv_bytes = out.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Tahmin Sonuçlarını CSV İndir",
                    data=csv_bytes,
                    file_name="churn_predictions.csv",
                    mime="text/csv",
                )

    with tab_perf:
        st.subheader("Final Test Sonuçları")
        test_metrics = load_json_if_exists(str(TEST_METRICS_JSON))
        if test_metrics:
            d_m = test_metrics["test_at_default_threshold"]
            o_m = test_metrics["test_at_optimal_threshold"]
            t1, t2, t3, t4 = st.columns(4)
            t1.metric("Test ROC-AUC", f"{test_metrics['test_roc_auc']:.4f}")
            t2.metric("Test PR-AUC", f"{test_metrics['test_pr_auc']:.4f}")
            t3.metric(f"F1 (t={o_m['threshold']:.2f})", f"{o_m['f1']:.4f}", delta=f"{o_m['f1'] - d_m['f1']:+.4f} vs t=0.50")
            t4.metric(f"Recall (t={o_m['threshold']:.2f})", f"{o_m['recall']:.4f}", delta=f"{o_m['recall'] - d_m['recall']:+.4f} vs t=0.50")

        base_df = load_csv_if_exists(str(BASELINE_CSV))
        if base_df is not None:
            st.markdown("**Baz Modeller — StratifiedKFold(5) CV**")
            cols = ["model", "accuracy_mean", "precision_mean", "recall_mean", "f1_mean", "roc_auc_mean", "pr_auc_mean"]
            st.dataframe(base_df[[c for c in cols if c in base_df.columns]], hide_index=True)

        tune_df = load_csv_if_exists(str(TUNING_CSV))
        if tune_df is not None:
            st.markdown("**Hiperparametre Optimizasyonu Sonuçları**")
            cols = ["model", "search_method", "baseline_roc_auc", "roc_auc_mean", "roc_auc_delta", "pr_auc_mean", "f1_mean", "recall_mean", "precision_mean"]
            st.dataframe(tune_df[[c for c in cols if c in tune_df.columns]], hide_index=True)

        st.markdown("**Değerlendirme ve EDA Grafikleri**")
        chart_items = [
            ("05_confusion_matrix.png", "Confusion Matrix (t=0.50 vs CV-Optimal F1)"),
            ("06_roc_pr_curves.png", "ROC ve Precision-Recall Eğrileri"),
            ("07_threshold_tradeoff.png", "Karar Eşiği Analizi (Eğitim OOF)"),
            ("08_feature_importance.png", "Permütasyon Öznitelik Önemi"),
            ("01_churn_distribution.png", "Hedef Değişken (Churn) Dağılımı"),
            ("03_categorical_churn_rates.png", "Kategorik Kırılımlarda Churn Oranları"),
        ]
        for idx in range(0, len(chart_items), 2):
            col_a, col_b = st.columns(2)
            for col_ui, (fname, caption) in zip((col_a, col_b), chart_items[idx : idx + 2]):
                fpath = FIG_DIR / fname
                if fpath.exists():
                    col_ui.image(str(fpath), caption=caption)


if __name__ == "__main__":
    main()
