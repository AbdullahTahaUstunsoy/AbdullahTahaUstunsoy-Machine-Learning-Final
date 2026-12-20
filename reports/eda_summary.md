# Keşifsel Veri Analizi (EDA) Özeti — Telco Customer Churn

Bu rapor, `python -m src.eda` çıktıları ve `reports/figures/` altındaki 4 grafiğin temel bulgularını özetler.

## 1. Veri Kalitesi ve Genel Yapı
- **Boyut:** 7.043 satır × 21 sütun (`customerID`, `Churn` ve 19 öznitelik).
- **Tekrar kayıtlar:** Tam tekrarlayan satır sayısı `0`, tekil `customerID` sayısı `7.043`. `customerID` hariç `22` fazla tekrar eden satır (42 satırlık grup) vardır; tamamı `tenure = 1` ve `Month-to-month` sözleşmeli yeni müşterilerden oluştuğu için (26'sı `InternetService = No`) veri hatası olarak değerlendirilip silinmemiştir.
- **Eksik/kirli değerler:** Ham `NaN` yoktur; ancak `TotalCharges` metin (`object`) tipindedir ve sayıya çevrildiğinde **11 adet boşluk** `NaN` olur. Bu 11 satırın tamamında `tenure = 0` ve `Churn = No` olup 10'u `Two year`, 1'i `One year` sözleşmelidir.
- **Veri sızıntısını önleme kararı:** Eksik değer doldurma (`SimpleImputer`) burada değil, `train_test_split` sonrası `Pipeline` içinde yapılacaktır.

## 2. Hedef Değişken Dağılımı (`01_churn_distribution.png`)
| Sınıf | Adet | Oran (%) |
| --- | ---: | ---: |
| `No` (0) | 5.174 | 73,46 |
| `Yes` (1) | 1.869 | 26,54 |

- Sınıf dengesizliği oranı **2,77:1**'dir.
- **Modelleme etkisi:** Eğitim/test ayrımında `stratify=y` kullanılmalı; değerlendirmede tek başına *Accuracy* yerine **F1, Recall, Precision ve ROC-AUC** takip edilmelidir.

## 3. Sayısal Öznitelikler (`02_numeric_distributions.png`)
| Öznitelik | n | Min | Q1 | Medyan | Ortalama | Q3 | Maks | Std | Skewness | IQR Aykırı |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tenure` | 7.043 | 0,00 | 9,00 | 29,00 | 32,37 | 55,00 | 72,00 | 24,56 | 0,24 | 0 |
| `MonthlyCharges` | 7.043 | 18,25 | 35,50 | 70,35 | 64,76 | 89,85 | 118,75 | 30,09 | -0,22 | 0 |
| `TotalCharges` | 7.032 | 18,80 | 401,45 | 1.397,48 | 2.283,30 | 3.794,74 | 8.684,80 | 2.266,77 | 0,96 | 0 |

`Churn` kırılımında medyan ve ortalamalar:
- **`tenure`:** `No` ort. `37,57` (medyan `38,0`) vs `Yes` ort. `17,98` (medyan `10,0`) — ayrılanlar belirgin biçimde yeni müşteriler.
- **`MonthlyCharges`:** `No` ort. `61,27` (medyan `64,43`) vs `Yes` ort. `74,44` (medyan `79,65`) — ayrılanların aylık ücreti daha yüksek.
- **`TotalCharges`:** `No` ort. `2.555,34` (medyan `1.683,60`) vs `Yes` ort. `1.531,80` (medyan `703,55`) — `tenure` kısa olduğu için toplam harcama düşük kalıyor.

## 4. Kategorik Kırılımlar (`03_categorical_churn_rates.png`)
- **`Contract`:** `Month-to-month` **%42,71** (3.875) | `One year` %11,27 (1.473) | `Two year` **%2,83** (1.695) → ~15,1 kat fark.
- **`PaymentMethod`:** `Electronic check` **%45,29** (2.365) | `Mailed check` %19,11 (1.612) | `Bank transfer (automatic)` %16,71 (1.544) | `Credit card (automatic)` %15,24 (1.522) → ~2,97 kat fark.
- **`InternetService`:** `Fiber optic` **%41,89** (3.096, ort. aylık ücret `91,50`) | `DSL` %18,96 (2.421, ort. `58,10`) | `No` %7,40 (1.526, ort. `21,08`) → Fiber/DSL ~2,21 kat fark.
- **`TechSupport`:** `No` **%41,64** (3.473) | `Yes` %15,17 (2.044) | `No internet service` %7,40 (1.526) → ~2,75 kat fark.
- **`OnlineSecurity`:** `No` **%41,77** (3.498) | `Yes` %14,61 (2.019) | `No internet service` %7,40 (1.526) → ~2,86 kat fark.
- **`SeniorCitizen`:** `1` **%41,68** (1.142) | `0` %23,61 (5.901) → ~1,77 kat fark.

## 5. Korelasyon (`04_correlation_heatmap.png`)
- `tenure` ile `TotalCharges` arasında güçlü pozitif korelasyon (**r = 0,826**) ve `MonthlyCharges` ile `TotalCharges` arasında orta-güçlü pozitif korelasyon (**r = 0,651**) bulunur.
- `Churn` (`Churn_flag`) ile en güçlü doğrusal ilişkiler: `tenure` (**-0,352**), `TotalCharges` (**-0,199**), `MonthlyCharges` (**+0,193**), `SeniorCitizen` (**+0,151**).

## 6. Ön İşleme (Push 5) Kararları
1. `customerID` tahmin değeri taşımadığı için çıkarılır (`src/data_utils.py`).
2. `train_test_split(..., test_size=0.2, stratify=y, random_state=42)` uygulanır.
3. `ColumnTransformer` + `Pipeline` içinde:
   - Sayısal sütunlar (`tenure`, `MonthlyCharges`, `TotalCharges`): `SimpleImputer(strategy="median")` → `StandardScaler()`
   - İkili sayısal sütun (`SeniorCitizen`): `SimpleImputer(strategy="most_frequent")`
   - Kategorik sütunlar (15 adet): `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`
4. Sınıf dengesizliği için `class_weight="balanced"` (destekleyen modellerde) ve/veya karar eşiği ayarlaması karşılaştırmalı olarak ele alınır.
