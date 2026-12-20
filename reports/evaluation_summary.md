# Final Test Değerlendirme Özeti

Bu rapor, kaydedilmiş **`Gradient Boosting (Tuned)`** pipeline'ının (`models/best_model.joblib`) daha önce hiç görülmemiş **%20 test kümesi (1.409 satır)** üzerindeki performansını özetler.

## 1. Genelleme ve Sıralama Metrikleri
- **CV ROC-AUC (tuning):** `0.8507`
- **OOF ROC-AUC (train):** `0.8501`
- **Test ROC-AUC:** **`0.8467`** (CV–Test farkı: `-0.0040`)
- **Test PR-AUC:** **`0.6649`** (rastgele taban: `0.2654`)

## 2. Karar Eşiği Karşılaştırması (Test Sızıntısı Yok)
Optimal eşik **`t = 0.35`**, yalnızca `X_train` üzerinde 5-katmanlı *out-of-fold* olasılıklarıyla F1 skorunu maksimize ederek seçilmiştir (`07_threshold_tradeoff.png`).

| Eşik | Accuracy | Precision | Recall | F1-Score | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Varsayılan (`0.50`) | 0.8055 | 0.6748 | 0.5160 | 0.5848 | 942 | 93 | 181 | 193 |
| CV-Optimal F1 (`0.35`) | 0.7828 | 0.5717 | 0.7246 | 0.6392 | 832 | 203 | 103 | 271 |

- Varsayılan eşik `0.50` yerine `0.35` kullanıldığında kaçırılan ayrılan müşteri sayısı (`FN`) **181 → 103** düzeyine iner (**78 ek churn müşterisi** yakalanır); buna karşılık yanlış alarm (`FP`) **93 → 203** olur.

## 3. En Etkili 10 Öznitelik (Permütasyon Önemi, Test ROC-AUC)
| Öznitelik | Ortalama Düşüş | Std |
| --- | ---: | ---: |
| `tenure` | 0.0582 | 0.0027 |
| `Contract` | 0.0474 | 0.0052 |
| `InternetService` | 0.0100 | 0.0046 |
| `MonthlyCharges` | 0.0066 | 0.0029 |
| `OnlineSecurity` | 0.0066 | 0.0015 |
| `TotalCharges` | 0.0041 | 0.0012 |
| `TechSupport` | 0.0040 | 0.0015 |
| `PaymentMethod` | 0.0031 | 0.0011 |
| `MultipleLines` | 0.0026 | 0.0012 |
| `PaperlessBilling` | 0.0026 | 0.0011 |

## 4. Üretilen Grafikler
- `reports/figures/05_confusion_matrix.png`
- `reports/figures/06_roc_pr_curves.png`
- `reports/figures/07_threshold_tradeoff.png`
- `reports/figures/08_feature_importance.png`
