from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.data_utils import MODEL_DIR, REPORT_DIR, load_raw_data, prepare_features_and_target
from src.preprocessing import RANDOM_STATE, build_preprocessor, split_data

BASELINE_RESULTS_CSV = REPORT_DIR / "baseline_cv_results.csv"
TUNING_RESULTS_CSV = REPORT_DIR / "tuning_cv_results.csv"
BEST_MODEL_PATH = MODEL_DIR / "best_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


def _to_native(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    return value


def get_scoring() -> dict[str, object]:
    return {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": make_scorer(f1_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "precision": make_scorer(precision_score, zero_division=0),
        "accuracy": "accuracy",
    }


def build_searches(
    num_cols: list[str],
    bin_cols: list[str],
    cat_cols: list[str],
    cv: StratifiedKFold,
    scoring: dict[str, object],
) -> list[tuple[str, str, str, GridSearchCV | RandomizedSearchCV]]:
    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(num_cols, bin_cols, cat_cols, scale_numeric=True)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    lr_grid = {
        "classifier__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
        "classifier__class_weight": [None, "balanced"],
        "classifier__solver": ["lbfgs", "liblinear"],
    }
    lr_search = GridSearchCV(
        estimator=lr_pipe,
        param_grid=lr_grid,
        scoring=scoring,
        refit="roc_auc",
        cv=cv,
        n_jobs=-1,
    )

    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(num_cols, bin_cols, cat_cols, scale_numeric=False)),
            ("classifier", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
        ]
    )
    rf_dist = {
        "classifier__n_estimators": [200, 300, 400],
        "classifier__max_depth": [6, 8, 10, 12, None],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4, 8],
        "classifier__max_features": ["sqrt", "log2", 0.3],
        "classifier__class_weight": [None, "balanced"],
    }
    rf_search = RandomizedSearchCV(
        estimator=rf_pipe,
        param_distributions=rf_dist,
        n_iter=20,
        scoring=scoring,
        refit="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    gb_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(num_cols, bin_cols, cat_cols, scale_numeric=False)),
            ("classifier", GradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]
    )
    gb_dist = {
        "classifier__n_estimators": [100, 150, 200, 300],
        "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "classifier__max_depth": [2, 3, 4, 5],
        "classifier__min_samples_leaf": [1, 5, 10, 20],
        "classifier__subsample": [0.7, 0.85, 1.0],
    }
    gb_search = RandomizedSearchCV(
        estimator=gb_pipe,
        param_distributions=gb_dist,
        n_iter=20,
        scoring=scoring,
        refit="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return [
        ("Logistic Regression", "Logistic Regression (Tuned)", "GridSearchCV", lr_search),
        ("Random Forest", "Random Forest (Tuned)", "RandomizedSearchCV", rf_search),
        ("Gradient Boosting", "Gradient Boosting (Tuned)", "RandomizedSearchCV", gb_search),
    ]


def load_baseline_roc_auc(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return dict(zip(df["model"], df["roc_auc_mean"]))


def run_tuning() -> pd.DataFrame:
    raw_df = load_raw_data()
    X, y, num_cols, bin_cols, cat_cols = prepare_features_and_target(raw_df)
    X_train, X_test, y_train, _ = split_data(X, y)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = get_scoring()
    baseline_auc = load_baseline_roc_auc(BASELINE_RESULTS_CSV)

    print(f"Eğitim kümesi: {X_train.shape} | Ayrılan test (dokunulmadı): {X_test.shape}")
    print("Seçim ölçütü: refit='roc_auc' | Doğrulama: StratifiedKFold(5)\n")

    rows: list[dict[str, object]] = []
    fitted_searches: list[tuple[str, str, dict[str, object], GridSearchCV | RandomizedSearchCV]] = []

    for base_name, tuned_name, method, search in build_searches(num_cols, bin_cols, cat_cols, cv, scoring):
        t0 = time.perf_counter()
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        idx = int(search.best_index_)
        cvres = search.cv_results_
        best_params = {
            k.replace("classifier__", ""): _to_native(v)
            for k, v in search.best_params_.items()
        }

        row: dict[str, object] = {
            "model": tuned_name,
            "baseline_model": base_name,
            "search_method": method,
            "roc_auc_mean": round(float(cvres["mean_test_roc_auc"][idx]), 4),
            "roc_auc_std": round(float(cvres["std_test_roc_auc"][idx]), 4),
            "pr_auc_mean": round(float(cvres["mean_test_pr_auc"][idx]), 4),
            "f1_mean": round(float(cvres["mean_test_f1"][idx]), 4),
            "recall_mean": round(float(cvres["mean_test_recall"][idx]), 4),
            "precision_mean": round(float(cvres["mean_test_precision"][idx]), 4),
            "accuracy_mean": round(float(cvres["mean_test_accuracy"][idx]), 4),
            "search_time_sec": round(elapsed, 2),
            "best_params_json": json.dumps(best_params, ensure_ascii=False),
        }
        if base_name in baseline_auc:
            row["baseline_roc_auc"] = round(float(baseline_auc[base_name]), 4)
            row["roc_auc_delta"] = round(float(row["roc_auc_mean"]) - float(baseline_auc[base_name]), 4)

        rows.append(row)
        fitted_searches.append((tuned_name, method, best_params, search))

        delta_txt = f" (Δ={row['roc_auc_delta']:+.4f})" if "roc_auc_delta" in row else ""
        print(
            f"[{tuned_name:<28} | {method:<18}] "
            f"ROC-AUC={row['roc_auc_mean']:.4f}±{row['roc_auc_std']:.4f}{delta_txt} | "
            f"PR-AUC={row['pr_auc_mean']:.4f} | "
            f"F1={row['f1_mean']:.4f} | "
            f"Recall={row['recall_mean']:.4f} | "
            f"Prec={row['precision_mean']:.4f} | "
            f"Acc={row['accuracy_mean']:.4f} ({elapsed:.2f}s)"
        )
        print(f"  En iyi parametreler: {best_params}")

    results_df = pd.DataFrame(rows).sort_values("roc_auc_mean", ascending=False).reset_index(drop=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(TUNING_RESULTS_CSV, index=False)

    best_row = results_df.iloc[0]
    best_name, best_method, best_params, best_search = max(
        fitted_searches, key=lambda item: float(item[3].best_score_)
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_search.best_estimator_, BEST_MODEL_PATH)
    model_size_kb = BEST_MODEL_PATH.stat().st_size / 1024

    metadata = {
        "best_model_name": best_name,
        "search_method": best_method,
        "best_params": best_params,
        "cv_roc_auc_mean": float(best_row["roc_auc_mean"]),
        "cv_roc_auc_std": float(best_row["roc_auc_std"]),
        "cv_pr_auc_mean": float(best_row["pr_auc_mean"]),
        "cv_f1_mean": float(best_row["f1_mean"]),
        "cv_recall_mean": float(best_row["recall_mean"]),
        "cv_precision_mean": float(best_row["precision_mean"]),
        "cv_accuracy_mean": float(best_row["accuracy_mean"]),
        "decision_threshold": 0.5,
        "feature_columns": list(X.columns),
        "num_cols": num_cols,
        "bin_cols": bin_cols,
        "cat_cols": cat_cols,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "sklearn_version": sklearn.__version__,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    # Roundtrip doğrulaması (ham veri + NaN dahil güvenli çıkarım testi)
    loaded_pipe = joblib.load(BEST_MODEL_PATH)
    sample_probs = loaded_pipe.predict_proba(X_test.iloc[:3])[:, 1]

    print("\n=== EN İYİ MODEL ÖZETİ ===")
    print(f"Kazanan model : {best_name} ({best_method})")
    print(f"CV ROC-AUC    : {best_row['roc_auc_mean']:.4f} ± {best_row['roc_auc_std']:.4f}")
    print(f"Kaydedilen    : {BEST_MODEL_PATH} ({model_size_kb:.1f} KB)")
    print(f"Metadata      : {METADATA_PATH}")
    print(f"Sonuç tablosu : {TUNING_RESULTS_CSV}")
    print(f"Joblib yükleme & tahmin testi (ilk 3 satır): {np.round(sample_probs, 4).tolist()}")
    return results_df


if __name__ == "__main__":
    run_tuning()
