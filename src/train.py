from __future__ import annotations

import time

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.data_utils import REPORT_DIR, load_raw_data, prepare_features_and_target
from src.preprocessing import RANDOM_STATE, build_preprocessor, split_data

BASELINE_RESULTS_CSV = REPORT_DIR / "baseline_cv_results.csv"


def get_baseline_models() -> list[tuple[str, str, object, bool]]:
    return [
        ("Dummy (Most Frequent)", "baseline", DummyClassifier(strategy="most_frequent"), False),
        (
            "Logistic Regression",
            "linear",
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            True,
        ),
        (
            "Logistic Regression (Balanced)",
            "linear",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
            True,
        ),
        (
            "Random Forest",
            "bagging",
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=1),
            False,
        ),
        (
            "Random Forest (Balanced)",
            "bagging",
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            False,
        ),
        (
            "Gradient Boosting",
            "boosting",
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            False,
        ),
        (
            "SVC (RBF, Balanced)",
            "kernel_svm",
            SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_STATE),
            True,
        ),
    ]


def get_scoring() -> dict[str, object]:
    return {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }


def run_baseline_cv() -> pd.DataFrame:
    raw_df = load_raw_data()
    X, y, num_cols, bin_cols, cat_cols = prepare_features_and_target(raw_df)
    X_train, X_test, y_train, _ = split_data(X, y)

    print(f"Eğitim kümesi (CV için): {X_train.shape} | Ayrılan test (dokunulmadı): {X_test.shape}")
    print("Doğrulama stratejisi: StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = get_scoring()

    rows: list[dict[str, object]] = []
    for name, family, estimator, scale_numeric in get_baseline_models():
        t0 = time.perf_counter()
        pipe = Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(num_cols, bin_cols, cat_cols, scale_numeric=scale_numeric),
                ),
                ("classifier", estimator),
            ]
        )
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        elapsed = time.perf_counter() - t0

        row: dict[str, object] = {
            "model": name,
            "family": family,
            "scale_numeric": scale_numeric,
        }
        for metric in scoring:
            vals = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = round(float(vals.mean()), 4)
            row[f"{metric}_std"] = round(float(vals.std()), 4)
        row["fit_time_sec"] = round(elapsed, 2)
        rows.append(row)

        print(
            f"[{name:<30}] "
            f"ROC-AUC={row['roc_auc_mean']:.4f}±{row['roc_auc_std']:.4f} | "
            f"PR-AUC={row['pr_auc_mean']:.4f} | "
            f"F1={row['f1_mean']:.4f} | "
            f"Recall={row['recall_mean']:.4f} | "
            f"Prec={row['precision_mean']:.4f} | "
            f"Acc={row['accuracy_mean']:.4f} "
            f"({elapsed:.2f}s)"
        )

    results_df = pd.DataFrame(rows).sort_values("roc_auc_mean", ascending=False).reset_index(drop=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(BASELINE_RESULTS_CSV, index=False)

    display_cols = [
        "model",
        "accuracy_mean",
        "precision_mean",
        "recall_mean",
        "f1_mean",
        "roc_auc_mean",
        "pr_auc_mean",
    ]
    print("\n=== BAZ MODEL KARŞILAŞTIRMA TABLOSU (ROC-AUC'ye Göre Sıralı) ===")
    print(results_df[display_cols].to_string(index=False))
    print(f"\nKaydedildi: {BASELINE_RESULTS_CSV}")
    return results_df


if __name__ == "__main__":
    run_baseline_cv()
