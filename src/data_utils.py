from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
DEFAULT_CSV = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

ID_COL = "customerID"
TARGET_COL = "Churn"
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
BIN_COLS = ["SeniorCitizen"]


def get_dataset_path(csv_path: Path | None = None) -> Path:
    if csv_path is not None:
        return Path(csv_path)
    if DEFAULT_CSV.exists():
        return DEFAULT_CSV
    csv_files = sorted(DATA_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"{DATA_DIR} klasöründe CSV dosyası bulunamadı. "
            "Veri setini data/ altına .csv uzantısıyla kopyalayın."
        )
    return csv_files[0]


def load_raw_data(csv_path: Path | None = None) -> pd.DataFrame:
    path = get_dataset_path(csv_path)
    return pd.read_csv(path)


def convert_total_charges(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    cleaned = df.copy()
    cleaned["TotalCharges"] = pd.to_numeric(
        cleaned["TotalCharges"].astype(str).str.strip(),
        errors="coerce",
    )
    blank_mask = cleaned["TotalCharges"].isna()
    blank_count = int(blank_mask.sum())
    if blank_count > 0 and "tenure" in cleaned.columns:
        assert (cleaned.loc[blank_mask, "tenure"] == 0).all(), (
            "Beklenmeyen durum: tenure != 0 olan satırda eksik TotalCharges var!"
        )
    return cleaned, blank_count


def prepare_features_and_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str], list[str]]:
    cleaned, _ = convert_total_charges(df)

    if ID_COL in cleaned.columns:
        cleaned = cleaned.drop(columns=[ID_COL])

    y_mapped = cleaned[TARGET_COL].astype(str).str.strip().map({"No": 0, "Yes": 1})
    if y_mapped.isna().any():
        unexpected = cleaned.loc[y_mapped.isna(), TARGET_COL].unique().tolist()
        raise ValueError(f"Beklenmeyen Churn değerleri: {unexpected}")
    y = y_mapped.astype(int)

    X = cleaned.drop(columns=[TARGET_COL])
    num_cols = [c for c in NUM_COLS if c in X.columns]
    bin_cols = [c for c in BIN_COLS if c in X.columns]
    cat_cols = [c for c in X.columns if c not in num_cols + bin_cols]
    return X, y, num_cols, bin_cols, cat_cols


if __name__ == "__main__":
    raw_df = load_raw_data()
    _, n_blank = convert_total_charges(raw_df)
    X, y, num_cols, bin_cols, cat_cols = prepare_features_and_target(raw_df)
    print(f"Yüklenen dosya: {get_dataset_path().name}")
    print(f"Ham boyut: {raw_df.shape}")
    print(f"TotalCharges dönüşüm sonrası NaN: {n_blank}")
    print(f"X boyutu: {X.shape} | y boyutu: {y.shape}")
    print(f"Sınıf dağılımı (0=No, 1=Yes): {y.value_counts().sort_index().to_dict()}")
    print(f"Sayısal ({len(num_cols)}): {num_cols}")
    print(f"İkili ({len(bin_cols)}): {bin_cols}")
    print(f"Kategorik ({len(cat_cols)}): {cat_cols}")
