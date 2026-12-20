from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.data_utils import (
    FIG_DIR,
    MODEL_DIR,
    REPORT_DIR,
    load_raw_data,
    prepare_features_and_target,
)
from src.preprocessing import RANDOM_STATE, split_data

BEST_MODEL_PATH = MODEL_DIR / "best_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
TEST_METRICS_JSON = REPORT_DIR / "test_metrics.json"
EVAL_SUMMARY_MD = REPORT_DIR / "evaluation_summary.md"

sns.set_theme(style="whitegrid")


def compute_metrics(
    y_true: pd.Series,
    probs: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return {
        "threshold": round(float(threshold), 2),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def find_optimal_oof_threshold(
    pipeline: object,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[float, np.ndarray, pd.DataFrame]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = cross_val_predict(
        clone(pipeline),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    thresholds = np.linspace(0.10, 0.85, 151)
    rows = []
    for th in thresholds:
        preds = (oof_probs >= th).astype(int)
        rows.append(
            {
                "threshold": float(th),
                "precision": float(precision_score(y_train, preds, zero_division=0)),
                "recall": float(recall_score(y_train, preds, zero_division=0)),
                "f1": float(f1_score(y_train, preds, zero_division=0)),
                "accuracy": float(accuracy_score(y_train, preds)),
            }
        )
    curve_df = pd.DataFrame(rows)
    best_idx = int(curve_df["f1"].idxmax())
    opt_threshold = round(float(curve_df.loc[best_idx, "threshold"]), 2)
    return opt_threshold, oof_probs, curve_df


def save_plots(
    y_test: pd.Series,
    test_probs: np.ndarray,
    opt_threshold: float,
    oof_curve: pd.DataFrame,
    perm_df: pd.DataFrame,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 05: Side-by-side Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    configs = [
        ("Varsayılan Eşik (t = 0.50)", 0.50),
        (f"CV-Optimal F1 Eşiği (t = {opt_threshold:.2f})", opt_threshold),
    ]
    for ax, (title, th) in zip(axes, configs):
        preds = (test_probs >= th).astype(int)
        cm = confusion_matrix(y_test, preds)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Tahmin: No", "Tahmin: Yes"],
            yticklabels=["Gerçek: No", "Gerçek: Yes"],
            annot_kws={"size": 12},
            ax=ax,
        )
        f1 = f1_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        prec = precision_score(y_test, preds, zero_division=0)
        ax.set_title(f"{title}\nF1={f1:.3f} | Recall={rec:.3f} | Precision={prec:.3f}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 06: ROC and Precision-Recall Curves
    fpr, tpr, _ = roc_curve(y_test, test_probs)
    roc_auc = roc_auc_score(y_test, test_probs)
    prec_c, rec_c, _ = precision_recall_curve(y_test, test_probs)
    pr_auc = average_precision_score(y_test, test_probs)
    baseline_rate = float(y_test.mean())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, color="#2b6cb0", lw=2, label=f"Model (ROC-AUC = {roc_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], color="#718096", lw=1.2, linestyle="--", label="Rastgele (0.5000)")
    for label, th, color in [("t=0.50", 0.50, "#dd6b20"), (f"t={opt_threshold:.2f}", opt_threshold, "#e53e3e")]:
        preds = (test_probs >= th).astype(int)
        tn, fp, _, tp = confusion_matrix(y_test, preds).ravel()
        axes[0].scatter([fp / (fp + tn)], [tp / (tp + (y_test.sum() - tp))], color=color, s=70, zorder=5, label=label)
    axes[0].set_title("ROC Eğrisi (Test Kümesi)")
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")

    axes[1].plot(rec_c, prec_c, color="#2b6cb0", lw=2, label=f"Model (PR-AUC = {pr_auc:.4f})")
    axes[1].axhline(baseline_rate, color="#718096", lw=1.2, linestyle="--", label=f"Rastgele ({baseline_rate:.4f})")
    for label, th, color in [("t=0.50", 0.50, "#dd6b20"), (f"t={opt_threshold:.2f}", opt_threshold, "#e53e3e")]:
        preds = (test_probs >= th).astype(int)
        axes[1].scatter(
            [recall_score(y_test, preds, zero_division=0)],
            [precision_score(y_test, preds, zero_division=0)],
            color=color,
            s=70,
            zorder=5,
            label=label,
        )
    axes[1].set_title("Precision-Recall Eğrisi (Test Kümesi)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # 07: Threshold Trade-off (OOF Train)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(oof_curve["threshold"], oof_curve["precision"], label="Precision", lw=2, color="#2b6cb0")
    ax.plot(oof_curve["threshold"], oof_curve["recall"], label="Recall", lw=2, color="#e53e3e")
    ax.plot(oof_curve["threshold"], oof_curve["f1"], label="F1-Score", lw=2.2, color="#2f855a")
    ax.axvline(0.50, color="#dd6b20", linestyle="--", lw=1.3, label="Varsayılan (0.50)")
    ax.axvline(opt_threshold, color="#1a202c", linestyle=":", lw=1.6, label=f"Optimal F1 ({opt_threshold:.2f})")
    ax.set_title("Karar Eşiği Analizi (Eğitim OOF — Test Sızıntısı Yok)")
    ax.set_xlabel("Karar Eşiği (Threshold)")
    ax.set_ylabel("Metrik Değeri")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_threshold_tradeoff.png", dpi=150)
    plt.close(fig)

    # 08: Permutation Feature Importance (Top 12 raw features)
    top_df = perm_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(top_df["feature"], top_df["importance_mean"], xerr=top_df["importance_std"], color="#3182ce", ecolor="#2d3748", capsize=3)
    ax.set_title("Öznitelik Önemi — Permütasyon (Test ROC-AUC Düşüşü, İlk 12)")
    ax.set_xlabel("Ortalama ROC-AUC Düşüşü")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_feature_importance.png", dpi=150)
    plt.close(fig)


def write_summary_md(payload: dict[str, object], perm_df: pd.DataFrame) -> None:
    d_m = payload["test_at_default_threshold"]
    o_m = payload["test_at_optimal_threshold"]
    cm_d = d_m["confusion_matrix"]
    cm_o = o_m["confusion_matrix"]
    top_lines = "\n".join(
        f"| `{row.feature}` | {row.importance_mean:.4f} | {row.importance_std:.4f} |"
        for row in perm_df.head(10).itertuples(index=False)
    )

    md = f"""# Final Test Değerlendirme Özeti

Bu rapor, kaydedilmiş **`{payload['best_model_name']}`** pipeline'ının (`models/best_model.joblib`) daha önce hiç görülmemiş **%20 test kümesi (1.409 satır)** üzerindeki performansını özetler.

## 1. Genelleme ve Sıralama Metrikleri
- **CV ROC-AUC (tuning):** `{payload['cv_roc_auc_mean']:.4f}`
- **OOF ROC-AUC (train):** `{payload['oof_roc_auc']:.4f}`
- **Test ROC-AUC:** **`{payload['test_roc_auc']:.4f}`** (CV–Test farkı: `{payload['cv_test_roc_auc_gap']:+.4f}`)
- **Test PR-AUC:** **`{payload['test_pr_auc']:.4f}`** (rastgele taban: `{payload['test_positive_rate']:.4f}`)

## 2. Karar Eşiği Karşılaştırması (Test Sızıntısı Yok)
Optimal eşik **`t = {o_m['threshold']:.2f}`**, yalnızca `X_train` üzerinde 5-katmanlı *out-of-fold* olasılıklarıyla F1 skorunu maksimize ederek seçilmiştir (`07_threshold_tradeoff.png`).

| Eşik | Accuracy | Precision | Recall | F1-Score | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Varsayılan (`0.50`) | {d_m['accuracy']:.4f} | {d_m['precision']:.4f} | {d_m['recall']:.4f} | {d_m['f1']:.4f} | {cm_d['tn']} | {cm_d['fp']} | {cm_d['fn']} | {cm_d['tp']} |
| CV-Optimal F1 (`{o_m['threshold']:.2f}`) | {o_m['accuracy']:.4f} | {o_m['precision']:.4f} | {o_m['recall']:.4f} | {o_m['f1']:.4f} | {cm_o['tn']} | {cm_o['fp']} | {cm_o['fn']} | {cm_o['tp']} |

- Varsayılan eşik `0.50` yerine `{o_m['threshold']:.2f}` kullanıldığında kaçırılan ayrılan müşteri sayısı (`FN`) **{cm_d['fn']} → {cm_o['fn']}** düzeyine iner (**{cm_d['fn'] - cm_o['fn']} ek churn müşterisi** yakalanır); buna karşılık yanlış alarm (`FP`) **{cm_d['fp']} → {cm_o['fp']}** olur.

## 3. En Etkili 10 Öznitelik (Permütasyon Önemi, Test ROC-AUC)
| Öznitelik | Ortalama Düşüş | Std |
| --- | ---: | ---: |
{top_lines}

## 4. Üretilen Grafikler
- `reports/figures/05_confusion_matrix.png`
- `reports/figures/06_roc_pr_curves.png`
- `reports/figures/07_threshold_tradeoff.png`
- `reports/figures/08_feature_importance.png`
"""
    EVAL_SUMMARY_MD.write_text(md, encoding="utf-8")


def run_evaluation() -> None:
    raw_df = load_raw_data()
    X, y, _, _, _ = prepare_features_and_target(raw_df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    best_pipe = joblib.load(BEST_MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    opt_threshold, oof_probs, oof_curve = find_optimal_oof_threshold(best_pipe, X_train, y_train)
    oof_roc_auc = float(roc_auc_score(y_train, oof_probs))
    oof_pr_auc = float(average_precision_score(y_train, oof_probs))
    oof_opt_metrics = compute_metrics(y_train, oof_probs, opt_threshold)

    test_probs = best_pipe.predict_proba(X_test)[:, 1]
    test_roc_auc = float(roc_auc_score(y_test, test_probs))
    test_pr_auc = float(average_precision_score(y_test, test_probs))
    default_metrics = compute_metrics(y_test, test_probs, 0.50)
    optimal_metrics = compute_metrics(y_test, test_probs, opt_threshold)

    perm = permutation_importance(
        best_pipe,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_df = (
        pd.DataFrame(
            {
                "feature": X_test.columns,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    save_plots(y_test, test_probs, opt_threshold, oof_curve, perm_df)

    cv_roc_auc = float(metadata["cv_roc_auc_mean"])
    payload: dict[str, object] = {
        "best_model_name": metadata["best_model_name"],
        "cv_roc_auc_mean": round(cv_roc_auc, 4),
        "oof_roc_auc": round(oof_roc_auc, 4),
        "oof_pr_auc": round(oof_pr_auc, 4),
        "oof_at_optimal_threshold": oof_opt_metrics,
        "test_roc_auc": round(test_roc_auc, 4),
        "test_pr_auc": round(test_pr_auc, 4),
        "cv_test_roc_auc_gap": round(test_roc_auc - cv_roc_auc, 4),
        "test_positive_rate": round(float(y_test.mean()), 4),
        "test_at_default_threshold": default_metrics,
        "test_at_optimal_threshold": optimal_metrics,
        "top_permutation_features": [
            {
                "feature": str(r.feature),
                "importance_mean": round(float(r.importance_mean), 4),
                "importance_std": round(float(r.importance_std), 4),
            }
            for r in perm_df.head(10).itertuples(index=False)
        ],
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    TEST_METRICS_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_summary_md(payload, perm_df)

    metadata["default_threshold"] = 0.5
    metadata["decision_threshold"] = opt_threshold
    metadata["oof_roc_auc"] = round(oof_roc_auc, 4)
    metadata["test_roc_auc"] = round(test_roc_auc, 4)
    metadata["test_pr_auc"] = round(test_pr_auc, 4)
    metadata["test_f1_at_decision_threshold"] = optimal_metrics["f1"]
    metadata["test_recall_at_decision_threshold"] = optimal_metrics["recall"]
    metadata["test_precision_at_decision_threshold"] = optimal_metrics["precision"]
    metadata["test_accuracy_at_decision_threshold"] = optimal_metrics["accuracy"]
    metadata["top_features"] = [str(r.feature) for r in perm_df.head(5).itertuples(index=False)]
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== FINAL TEST DEĞERLENDİRMESİ ===")
    print(f"Model        : {metadata['best_model_name']}")
    print(f"CV ROC-AUC   : {cv_roc_auc:.4f} | OOF ROC-AUC: {oof_roc_auc:.4f} | Test ROC-AUC: {test_roc_auc:.4f} (fark: {test_roc_auc - cv_roc_auc:+.4f})")
    print(f"Test PR-AUC  : {test_pr_auc:.4f} (rastgele taban: {y_test.mean():.4f})")
    print(f"\n[Varsayılan t=0.50] Acc={default_metrics['accuracy']:.4f} | Prec={default_metrics['precision']:.4f} | Rec={default_metrics['recall']:.4f} | F1={default_metrics['f1']:.4f} | CM={default_metrics['confusion_matrix']}")
    print(f"[Optimal    t={opt_threshold:.2f}] Acc={optimal_metrics['accuracy']:.4f} | Prec={optimal_metrics['precision']:.4f} | Rec={optimal_metrics['recall']:.4f} | F1={optimal_metrics['f1']:.4f} | CM={optimal_metrics['confusion_matrix']}")
    print("\nİlk 8 Permütasyon Özniteliği:")
    print(perm_df.head(8).round(4).to_string(index=False))
    print(f"\nKaydedildi: {TEST_METRICS_JSON}, {EVAL_SUMMARY_MD}, {METADATA_PATH} ve 05–08 grafikleri.")


if __name__ == "__main__":
    run_evaluation()
