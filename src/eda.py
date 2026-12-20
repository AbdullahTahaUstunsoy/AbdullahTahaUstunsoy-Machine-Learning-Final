from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_utils import FIG_DIR, ID_COL, TARGET_COL, convert_total_charges, load_raw_data

sns.set_theme(style="whitegrid")
PALETTE = {"No": "#2b6cb0", "Yes": "#e53e3e"}
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT_COLS = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "TechSupport",
    "OnlineSecurity",
    "SeniorCitizen",
]


def print_overview(raw_df: pd.DataFrame) -> pd.DataFrame:
    print("=== 1. GENEL BAKIŞ ===")
    print(f"Satır x Sütun: {raw_df.shape}")
    print(f"Tam tekrarlayan satır (duplicate): {raw_df.duplicated().sum()}")
    if ID_COL in raw_df.columns:
        print(f"Tekil {ID_COL} sayısı: {raw_df[ID_COL].nunique()}")
        dup_no_id = raw_df.drop(columns=[ID_COL]).duplicated().sum()
        print(f"{ID_COL} hariç tekrarlayan satır: {dup_no_id}")

    print("\n=== 2. EKSİK VE KİRLİ DEĞER KONTROLÜ ===")
    na_raw = raw_df.isna().sum()
    print(na_raw[na_raw > 0] if (na_raw > 0).any() else "Ham NaN yok.")

    df, blank_count = convert_total_charges(raw_df)
    print(f"TotalCharges sayısal dönüşüm sonrası eksik (boşluk) satır: {blank_count}")
    if blank_count > 0:
        cols = [ID_COL, "tenure", "Contract", "MonthlyCharges", "TotalCharges", TARGET_COL]
        print(df.loc[df["TotalCharges"].isna(), cols].to_string(index=False))

    print("\n=== 3. HEDEF DEĞİŞKEN (Churn) DAĞILIMI ===")
    counts = df[TARGET_COL].value_counts().reindex(["No", "Yes"])
    pct = (counts / len(df) * 100).round(2)
    print(pd.DataFrame({"adet": counts, "yuzde": pct}))

    print("\n=== 4. SAYISAL ÖZNİTELİK İSTATİSTİKLERİ VE AYKIRI DEĞER (IQR) ===")
    stats = df[NUM_COLS].describe().T[["count", "min", "25%", "50%", "mean", "75%", "max", "std"]]
    stats["skewness"] = df[NUM_COLS].skew()
    print(stats.round(2))
    for col in NUM_COLS:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((df[col] < lower) | (df[col] > upper)).sum())
        print(f"  {col}: Alt={lower:.2f}, Üst={upper:.2f}, IQR aykırı sayısı={n_out}")

    return df


def save_eda_figures(df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    work = df.copy()
    work["Churn_flag"] = (work[TARGET_COL].astype(str).str.strip() == "Yes").astype(int)

    # 01: Hedef sınıf dağılımı
    counts = work[TARGET_COL].value_counts().reindex(["No", "Yes"])
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index, counts.values, color=[PALETTE["No"], PALETTE["Yes"]], width=0.55)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{int(h)}\n(%{h / len(work) * 100:.1f})",
            (bar.get_x() + bar.get_width() / 2, h),
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_title("Hedef Değişken (Churn) Dağılımı")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Müşteri Sayısı")
    ax.set_ylim(0, counts.max() * 1.2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_churn_distribution.png", dpi=150)
    plt.close(fig)

    # 02: Sayısal dağılımlar ve boxplot
    fig, axes = plt.subplots(2, len(NUM_COLS), figsize=(15, 8))
    for i, col in enumerate(NUM_COLS):
        sns.histplot(
            data=work,
            x=col,
            hue=TARGET_COL,
            hue_order=["No", "Yes"],
            palette=PALETTE,
            kde=True,
            stat="density",
            common_norm=False,
            ax=axes[0, i],
        )
        axes[0, i].set_title(f"{col} Dağılımı")
        data_no = work.loc[work[TARGET_COL] == "No", col].dropna()
        data_yes = work.loc[work[TARGET_COL] == "Yes", col].dropna()
        bp = axes[1, i].boxplot(
            [data_no, data_yes],
            patch_artist=True,
            medianprops={"color": "#1a202c", "linewidth": 1.5},
        )
        for patch, color in zip(bp["boxes"], [PALETTE["No"], PALETTE["Yes"]]):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        axes[1, i].set_xticks([1, 2])
        axes[1, i].set_xticklabels(["No", "Yes"])
        axes[1, i].set_title(f"{col} vs Churn")
        axes[1, i].set_xlabel("Churn")
        axes[1, i].set_ylabel(col)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_numeric_distributions.png", dpi=150)
    plt.close(fig)

    # 03: Kategorik değişkenlere göre Churn oranları
    print("\n=== 5. KATEGORİK ÖZNİTELİKLERE GÖRE CHURN ORANLARI ===")
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, col in zip(axes.flat, CAT_COLS):
        summary = (
            work.groupby(col)["Churn_flag"]
            .agg(adet="count", churn_orani="mean")
            .sort_values("churn_orani", ascending=False)
        )
        summary["churn_orani_pct"] = (summary["churn_orani"] * 100).round(2)
        print(f"\n-- {col} --")
        print(summary[["adet", "churn_orani_pct"]])

        labels = [str(v) for v in summary.index]
        vals = summary["churn_orani_pct"].values
        colors = [cmap(0.2 + 0.6 * k / max(len(labels) - 1, 1)) for k in range(len(labels))]
        bars = ax.bar(labels, vals, color=colors)
        ax.set_title(f"{col} -> Churn Oranı (%)")
        ax.set_ylabel("Churn (%)")
        ax.set_ylim(0, max(vals.max() * 1.22, 5))
        ax.tick_params(axis="x", rotation=18)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"%{h:.1f}",
                (bar.get_x() + bar.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_categorical_churn_rates.png", dpi=150)
    plt.close(fig)

    # 04: Sayısal korelasyon matrisi
    corr_cols = ["SeniorCitizen", *NUM_COLS, "Churn_flag"]
    corr = work[corr_cols].corr()
    print("\n=== 6. KORELASYON MATRİSİ ===")
    print(corr.round(3))

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Sayısal Öznitelikler Korelasyon Matrisi")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    print(f"\nGrafikler kaydedildi: {FIG_DIR}")


def run_eda() -> None:
    raw_df = load_raw_data()
    df = print_overview(raw_df)
    save_eda_figures(df)


if __name__ == "__main__":
    run_eda()
