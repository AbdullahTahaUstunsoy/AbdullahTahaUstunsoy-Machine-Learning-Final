# Telco Customer Churn Tahmini — Uçtan Uca Makine Öğrenmesi Projesi

Bu proje, IBM/Kaggle **Telco Customer Churn** veri seti üzerinde uçtan uca bir ikili sınıflandırma (müşteri kaybı tahmini) pipeline'ı geliştirir ve eğitilmiş modeli etkileşimli bir **Streamlit** web arayüzüyle sunar.

- **Yazar:** Abdullah Taha Üstünsoy
- **Problem Tipi:** İkili Sınıflandırma (`Churn`: `No=0`, `Yes=1`)
- **Doğrulama Stratejisi:** `%80/%20` stratified ayrım (`random_state=42`) + `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- **Final Model:** `Gradient Boosting (Tuned)` (`RandomizedSearchCV`, `models/best_model.joblib`, `236.2 KB`)

---

## 1. Veri Seti ve EDA Bulguları

- **Veri seti kaynağı (Kaggle):** https://www.kaggle.com/datasets/blastchar/telco-customer-churn (IBM Sample Data Sets — BlastChar)
- **Kaynak dosya:** `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Boyut:** `7.043` satır × `21` sütun (`customerID` çıkarıldıktan sonra `19` öznitelik: `3` sayısal, `1` ikili, `15` kategorik)
- **Hedef sınıf dengesizliği:** `No` = `5.174` (`%73,46`) | `Yes` = `1.869` (`%26,54`) → oran **`2,77:1`**
- **Veri kalitesi:**
  - Ham `NaN` yoktur; ancak `TotalCharges` metin tipindedir ve sayıya çevrildiğinde **`11` boşluk** `NaN` olur. Bu kayıtların tamamında `tenure = 0` ve `Churn = No` olup `10`'u `Two year`, `1`'i `One year` sözleşmelidir.
  - Tam tekrarlayan satır `0`'dır. `customerID` hariç `22` fazla tekrar eden satır (`42` satırlık grup) tamamı `tenure = 1` ve `Month-to-month` sözleşmeli yeni abonelerden oluştuğu için silinmemiştir.
- **Öne çıkan churn sinyalleri** (detaylar: [`reports/eda_summary.md`](reports/eda_summary.md)):
  - **Sözleşme (`Contract`):** `Month-to-month` `%42,71` vs `Two year` `%2,83` (~`15,1×` fark)
  - **Ödeme yöntemi (`PaymentMethod`):** `Electronic check` `%45,29` vs `Credit card (automatic)` `%15,24` (~`2,97×` fark)
  - **İnternet servisi (`InternetService`):** `Fiber optic` `%41,89` vs `DSL` `%18,96` vs `No` `%7,40`
  - **Korelasyon:** `tenure` ile `TotalCharges` arasında `r = 0,826`; `Churn` ile en güçlü doğrusal ilişki `tenure` (`r = -0,352`)

![Hedef Sınıf Dağılımı](reports/figures/01_churn_distribution.png)

---

## 2. Veri Sızıntısız Ön İşleme Mimarisi (`src/preprocessing.py`)

Tüm dönüşümler `train_test_split(..., stratify=y)` sonrasında **`ColumnTransformer` + `Pipeline`** içinde yalnızca eğitim kümesinde fit edilir (`X_train`: `5.634` satır, `8` `TotalCharges` boşluğu; `X_test`: `1.409` satır, `3` `TotalCharges` boşluğu).

| Grup | Sütunlar | İşlem |
| --- | --- | --- |
| Sayısal (`3`) | `tenure`, `MonthlyCharges`, `TotalCharges` | `SimpleImputer(strategy="median")` → isteğe bağlı `StandardScaler()` (lineer/SVM modellerde aktif) |
| İkili (`1`) | `SeniorCitizen` | `SimpleImputer(strategy="most_frequent")` |
| Kategorik (`15`) | `gender`, `Partner`, ..., `PaymentMethod` | `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")` |

Dönüşüm sonrası toplam **`45` öznitelik** elde edilir (`3` sayısal + `1` ikili + `41` one-hot).

---

## 3. Model Geliştirme ve Hiperparametre Optimizasyonu

### 3.1 Baz Modeller — `StratifiedKFold(5)` (`X_train`)

Sınıf dengesizliği nedeniyle tek başına *Accuracy* yanıltıcıdır (`Dummy` model `%73,46` doğrulukta `0.0000` F1 alır); bu yüzden **ROC-AUC, PR-AUC, F1, Recall ve Precision** birlikte takip edilmiştir.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gradient Boosting | 0.8033 | 0.6606 | 0.5338 | 0.5902 | **0.8478** | **0.6677** |
| Logistic Regression | 0.8019 | 0.6524 | 0.5431 | 0.5921 | 0.8461 | 0.6615 |
| Logistic Regression (Balanced) | 0.7483 | 0.5167 | **0.8013** | **0.6281** | 0.8459 | 0.6600 |
| SVC (RBF, Balanced) | 0.7503 | 0.5195 | 0.7806 | 0.6236 | 0.8263 | 0.6054 |
| Random Forest (Balanced) | 0.7867 | 0.6305 | 0.4742 | 0.5411 | 0.8231 | 0.6114 |
| Random Forest | 0.7859 | 0.6262 | 0.4816 | 0.5440 | 0.8215 | 0.6126 |
| Dummy (Most Frequent) | 0.7346 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2654 |

### 3.2 Hiperparametre Optimizasyonu (`src/tune.py`, `refit="roc_auc"`)

- Küçük ve deterministik uzayda **`GridSearchCV`** (`Logistic Regression`), geniş ağaç uzayında **`RandomizedSearchCV` (`n_iter=20`)** (`Random Forest`, `Gradient Boosting`) kullanıldı.

| Model | Yöntem | Baz ROC-AUC | Tuned ROC-AUC | Δ | PR-AUC | F1 | Recall | Precision | Accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gradient Boosting (Tuned)** | `RandomizedSearchCV` | 0.8478 | **0.8507 ± 0.0122** | `+0.0029` | **0.6720** | 0.5888 | 0.5251 | **0.6709** | **0.8055** |
| Random Forest (Tuned) | `RandomizedSearchCV` | 0.8215 | 0.8478 ± 0.0098 | **`+0.0263`** | 0.6616 | **0.6332** | **0.7893** | 0.5290 | 0.7574 |
| Logistic Regression (Tuned) | `GridSearchCV` | 0.8461 | 0.8463 ± 0.0128 | `+0.0002` | 0.6607 | 0.5968 | 0.5485 | 0.6557 | 0.8037 |

**Kazanan model parametreleri (`Gradient Boosting (Tuned)`):**
`{'subsample': 0.7, 'n_estimators': 300, 'min_samples_leaf': 5, 'max_depth': 2, 'learning_rate': 0.03}`

---

## 4. Final Test Değerlendirmesi (`src/evaluate.py`)

Test kümesine (`1.409` satır) eğitim ve optimizasyon sırasında hiç dokunulmamıştır. Karar eşiği (`t = 0.35`), test sızıntısını önlemek için yalnızca **`X_train` out-of-fold** olasılıkları üzerinde F1 maksimizasyonuyla seçilmiştir.

- **Test ROC-AUC:** **`0.8467`** (CV `0.8507` ile fark: `-0.0040`)
- **Test PR-AUC:** **`0.6649`** (rastgele taban `0.2654`'ün **`2,51×`** katı)

| Eşik | Accuracy | Precision | Recall | F1-Score | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Varsayılan (`0.50`) | **0.8055** | **0.6748** | 0.5160 | 0.5848 | 942 | 93 | 181 | 193 |
| CV-Optimal F1 (`0.35`) | 0.7828 | 0.5717 | **0.7246** | **0.6392** | 832 | 203 | **103** | **271** |

Eşiğin `0.50` → `0.35` çekilmesiyle kaçırılan ayrılan müşteri (`FN`) `181` → `103` düzeyine iner (**`78` ek churn müşterisi** yakalanır); yanlış alarm (`FP`) `93` → `203` olur (`+110`).

**En etkili ilk 5 öznitelik (permütasyon önemi, test ROC-AUC):** `tenure`, `Contract`, `InternetService`, `MonthlyCharges`, `OnlineSecurity` (detaylar: [`reports/evaluation_summary.md`](reports/evaluation_summary.md)).

![Confusion Matrix](reports/figures/05_confusion_matrix.png)
![ROC ve PR Eğrileri](reports/figures/06_roc_pr_curves.png)
![Karar Eşiği Analizi](reports/figures/07_threshold_tradeoff.png)
![Öznitelik Önemi](reports/figures/08_feature_importance.png)

---

## 5. Proje Dizin Yapısı

```text
├── app.py                              # Streamlit web arayüzü (tekil, toplu CSV, metrik sekmeleri)
├── requirements.txt                    # Python bağımlılıkları
├── .gitignore
├── README.md
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── models/
│   ├── best_model.joblib               # Ön işleme + en iyi model tek Pipeline
│   └── model_metadata.json             # Parametreler, eşik ve özet metrikler
├── reports/
│   ├── eda_summary.md
│   ├── baseline_cv_results.csv
│   ├── tuning_cv_results.csv
│   ├── test_metrics.json
│   ├── evaluation_summary.md
│   └── figures/                        # 01–08 EDA ve değerlendirme grafikleri
└── src/
    ├── __init__.py
    ├── data_utils.py                   # Ham veri yükleme, TotalCharges dönüşümü, şema
    ├── eda.py                          # EDA kontrolleri ve 01–04 grafik üretimi
    ├── preprocessing.py                # Stratified split ve ColumnTransformer builder
    ├── train.py                        # Baz çoklu model StratifiedKFold(5) eğitimi
    ├── tune.py                         # GridSearchCV / RandomizedSearchCV ve joblib kayıt
    └── evaluate.py                     # OOF eşik seçimi, test metrikleri ve 05–08 grafikler
```

---

## 6. Kurulum ve Çalıştırma

```bash
git clone git@github.com:AbdullahTahaUstunsoy/AbdullahTahaUstunsoy-Machine-Learning-Final.git
cd AbdullahTahaUstunsoy-Machine-Learning-Final

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Kaydedilmiş model (`models/best_model.joblib`) repoda hazır olduğundan arayüzü doğrudan başlatabilirsiniz:

```bash
streamlit run app.py
```

Tüm pipeline'ı sıfırdan yeniden üretmek için:

```bash
python -m src.data_utils
python -m src.eda
python -m src.preprocessing
python -m src.train
python -m src.tune
python -m src.evaluate
```

## 7. Streamlit Arayüzü Özellikleri

- **Tekil Müşteri Tahmini:** Türkçe etiketli form (modele orijinal İngilizce kategoriler gönderilir), bağımlı hizmet tutarlılık kuralları (`PhoneService=No`, `InternetService=No`), `tenure=0` için canlı `SimpleImputer` testi, etkileşimli karar eşiği slider'ı ve risk/koruyucu faktör notları.
- **Toplu CSV Tahmini:** `customerID` / `Churn` ve boş `TotalCharges` içeren ham CSV dosyalarını toplu skorlama ve indirme.
- **Model Performansı ve Grafikler:** Baz/tuning tabloları, test metrikleri ve `reports/figures/` görselleri.
