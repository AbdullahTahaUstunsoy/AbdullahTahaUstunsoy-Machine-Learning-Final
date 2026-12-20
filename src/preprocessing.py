from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_utils import load_raw_data, prepare_features_and_target

TEST_SIZE = 0.2
RANDOM_STATE = 42


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def build_preprocessor(
    num_cols: list[str],
    bin_cols: list[str],
    cat_cols: list[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    ohe_params: dict[str, object] = {"handle_unknown": "ignore"}
    if "sparse_output" in inspect.signature(OneHotEncoder).parameters:
        ohe_params["sparse_output"] = False
    else:
        ohe_params["sparse"] = False

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), num_cols),
            (
                "bin",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent"))]),
                bin_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(**ohe_params)),
                    ]
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )


if __name__ == "__main__":
    raw_df = load_raw_data()
    X, y, num_cols, bin_cols, cat_cols = prepare_features_and_target(raw_df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    print("=== 1. STRATIFIED SPLIT ===")
    print(f"X_train: {X_train.shape} | X_test: {X_test.shape}")
    print(
        f"y_train Yes oranı: %{y_train.mean() * 100:.2f} | "
        f"dağılım: {y_train.value_counts().sort_index().to_dict()}"
    )
    print(
        f"y_test  Yes oranı: %{y_test.mean() * 100:.2f} | "
        f"dağılım: {y_test.value_counts().sort_index().to_dict()}"
    )
    print(
        f"TotalCharges NaN -> train: {int(X_train['TotalCharges'].isna().sum())}, "
        f"test: {int(X_test['TotalCharges'].isna().sum())}"
    )

    preprocessor = build_preprocessor(num_cols, bin_cols, cat_cols, scale_numeric=True)
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    assert int(np.isnan(X_train_t).sum()) == 0
    assert int(np.isnan(X_test_t).sum()) == 0

    tc_idx = num_cols.index("TotalCharges")
    train_tc_median = preprocessor.named_transformers_["num"].named_steps["imputer"].statistics_[tc_idx]

    print("\n=== 2. VERİ SIZINTISI VE DÖNÜŞÜM KONTROLÜ ===")
    print(f"Öğrenilen TotalCharges medyanı (yalnız train): {train_tc_median:.2f}")
    print(f"Test TotalCharges medyanı (fit dışı): {X_test['TotalCharges'].median():.2f}")
    print(f"Tüm veri TotalCharges medyanı: {X['TotalCharges'].median():.2f}")
    print(f"Dönüştürülmüş boyut -> train: {X_train_t.shape}, test: {X_test_t.shape}")
    print(f"Toplam öznitelik sayısı: {len(feature_names)} | NaN: 0")
    print(
        f"Ölçekli train sayısal ortalama: {X_train_t[:, :len(num_cols)].mean(axis=0).round(4)} | "
        f"std: {X_train_t[:, :len(num_cols)].std(axis=0).round(4)}"
    )

    sample = X_test.iloc[[0]].copy()
    sample["Contract"] = "Five year"
    sample_t = preprocessor.transform(sample)
    print(
        f"Bilinmeyen kategori testi ('Contract=Five year') OK | "
        f"şekil: {sample_t.shape}, NaN: {int(np.isnan(sample_t).sum())}"
    )
