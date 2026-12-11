# AŞAMA 3 — Baseline Model Sonuçları

## Durum

Onaylanan Logistic Regression, SVM-RBF, Random Forest ve XGBoost modelleri leakage-kontrollü tekrarlı nested cross-validation ile değerlendirildi. Özgün model veya ablasyon uygulanmadı.

## Protokol

- Veri: UCI DARWIN, 174 katılımcı, 450 predictor; ID modele verilmedi.
- Dış değerlendirme: 10 tekrar × 5 stratified fold.
- İç model seçimi: 3-fold stratified CV; amaç ölçütü ROC-AUC.
- Median imputation, ANOVA SelectKBest, scaling ve hiperparametre seçimi yalnız dış eğitim katında öğrenildi.
- Sınıf kararı için önceden belirlenmiş eşik: 0.50.
- Aşağıdaki %95 aralıklar, on tekrarın fold-ortalaması üzerinden t-aralığıdır. Aynı 174 katılımcının tekrar kullanımından dolayı bağımsız dış-kohort güven aralığı değildir.

## Ortalama performans

| Model | ROC-AUC | Accuracy | Balanced accuracy | Macro-F1 | Sensitivity | Specificity | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| random_forest | 0.942 ± 0.006 [0.938, 0.946] | 0.853 ± 0.017 [0.841, 0.865] | 0.853 ± 0.017 [0.840, 0.865] | 0.853 ± 0.017 [0.840, 0.865] | 0.869 ± 0.032 [0.845, 0.892] | 0.836 ± 0.024 [0.819, 0.854] | 0.945 ± 0.007 [0.940, 0.950] |
| svm_rbf | 0.922 ± 0.010 [0.915, 0.929] | 0.847 ± 0.016 [0.836, 0.859] | 0.847 ± 0.016 [0.835, 0.858] | 0.847 ± 0.016 [0.835, 0.858] | 0.871 ± 0.021 [0.856, 0.886] | 0.822 ± 0.015 [0.812, 0.833] | 0.919 ± 0.014 [0.909, 0.929] |
| xgboost | 0.921 ± 0.010 [0.914, 0.928] | 0.837 ± 0.017 [0.824, 0.849] | 0.837 ± 0.017 [0.824, 0.849] | 0.837 ± 0.017 [0.824, 0.849] | 0.839 ± 0.023 [0.823, 0.856] | 0.834 ± 0.029 [0.814, 0.855] | 0.928 ± 0.008 [0.923, 0.934] |
| logistic_regression | 0.897 ± 0.010 [0.890, 0.904] | 0.831 ± 0.014 [0.821, 0.841] | 0.831 ± 0.014 [0.821, 0.842] | 0.831 ± 0.014 [0.821, 0.841] | 0.817 ± 0.022 [0.801, 0.832] | 0.846 ± 0.024 [0.828, 0.863] | 0.861 ± 0.019 [0.847, 0.875] |

Her hücre `ortalama ± SD [tekrar-ortalaması %95 t-aralığı]` biçimindedir.

## ROC-AUC ikili karşılaştırmaları

Wilcoxon testleri on tekrarın ROC-AUC fold-ortalamaları üzerinde yapıldı ve Holm düzeltmesi uygulandı.

| Model A | Model B | Ortalama fark (A−B) | Ham p | Holm p | Anlamlı |
|---|---|---:|---:|---:|---|
| logistic_regression | random_forest | -0.0454 | 0.0020 | 0.0117 | Evet |
| logistic_regression | svm_rbf | -0.0250 | 0.0020 | 0.0117 | Evet |
| logistic_regression | xgboost | -0.0236 | 0.0039 | 0.0117 | Evet |
| random_forest | svm_rbf | 0.0204 | 0.0020 | 0.0117 | Evet |
| random_forest | xgboost | 0.0218 | 0.0020 | 0.0117 | Evet |
| svm_rbf | xgboost | 0.0014 | 0.6953 | 0.6953 | Hayır |

Bu testler aynı 174 katılımcının aynı dış bölmeleri üzerindeki tekrarlı sonuçlarını kullanır. Anlamlılık, bu yeniden örnekleme düzeni içindeki eşleşmiş performans farkını gösterir; bağımsız bir dış popülasyonda üstünlük kanıtı değildir.

## Özellik seçimi kararlılığı

Her dış eğitim modelinde seçilen ANOVA özellik kümeleri karşılaştırıldı. Jaccard 1.0 aynı küme, 0.0 tamamen ayrık kümeler anlamına gelir.

| Model | Dış model sayısı | Ortalama seçilen özellik | Ortalama Jaccard | Medyan Jaccard | Min–maks |
|---|---:|---:|---:|---:|---:|
| logistic_regression | 50 | 61.8 | 0.483 | 0.485 | 0.237–0.765 |
| svm_rbf | 50 | 76.8 | 0.577 | 0.600 | 0.237–0.782 |
| random_forest | 50 | 84.0 | 0.629 | 0.636 | 0.485–0.837 |
| xgboost | 50 | 78.6 | 0.600 | 0.613 | 0.277–0.837 |

## Katılımcı düzeyi tahmin güvenilirliği

Her katılımcı on tekrarda birer kez held-out olarak tahmin edildi. `Olasılık kararsız` sayısı, AD olasılığının tekrarlar arası SD değeri en az 0.15 olan katılımcıları gösterir.

| Model | 10/10 doğru | En az yarısında yanlış | 10/10 yanlış | Olasılık kararsız | Ortalama hata oranı |
|---|---:|---:|---:|---:|---:|
| logistic_regression | 114 | 27 | 11 | 52 | 0.169 |
| svm_rbf | 123 | 26 | 13 | 32 | 0.153 |
| random_forest | 128 | 26 | 11 | 0 | 0.147 |
| xgboost | 116 | 26 | 11 | 48 | 0.163 |

## Bulguların değerlendirilmesi

- Random Forest en yüksek ortalama ROC-AUC (0.942) ve balanced accuracy (0.853) değerlerini verdi. Bu üstünlük yalnızca mevcut yeniden örnekleme düzeni için geçerlidir; bağımsız kohort doğrulaması değildir.
- SVM-RBF ile XGBoost arasında ROC-AUC bakımından anlamlı fark bulunmadı (Holm p=0.6953).
- Özellik seçimi tamamen kararlı değildir. Ortalama Jaccard değerleri 0.483–0.629 aralığındadır; dolayısıyla tek bir kat veya tek bir eğitim koşusundan çıkarılan “önemli özellik” listesi güvenilir kabul edilmemelidir.
- Random Forest 174 katılımcının 128'ini tüm tekrarlarda doğru sınıflandırmasına rağmen 11 katılımcıyı tüm tekrarlarda yanlış sınıflandırdı. Bu durum, ortalama performansın yanında katılımcı düzeyi sistematik hata kümelerinin de incelenmesi gerektiğini gösterir.
- Lojistik regresyon, SVM-RBF ve XGBoost'ta sırasıyla 52, 32 ve 48 katılımcının olasılık SD'si en az 0.15'tir. Random Forest olasılıklarının daha düşük değişkenliği doğrudan daha iyi kalibrasyon anlamına gelmez; ayrıca kalibrasyon deneyi yapılmamıştır.

## Üretilen kayıtlar

- `fold_metrics.csv`: 50 dış test katı × model ölçütleri ve seçilen hiperparametreler.
- `repetition_metrics.csv`: her model için on tekrarın pooled OOF ölçütleri.
- `predictions.csv`: katılımcı düzeyi held-out olasılıklar ve kararlar.
- `summary.csv`: ortalama, SD ve tekrar-düzeyi %95 aralıklar.
- `pairwise_auc.csv`: Holm-düzeltilmiş ikili ROC-AUC karşılaştırmaları.
- `selected_features.csv` ve `feature_frequency.csv`: dış-kat özellik seçimleri ve seçim sıklıkları.
- `feature_stability.csv`: dış-kat özellik kümelerinin Jaccard kararlılığı.
- `participant_reliability.csv`: on held-out tahminde katılımcı düzeyi hata ve olasılık değişkenliği.
- `run_config.json`: veri hash'i, ortam ve deney yapılandırması.

## Sınırlar

Sonuçlar aynı küçük kohortun tekrarlı yeniden örneklenmesine dayanır. Dış merkez doğrulaması, demografik değişkenler ve MCI/ayırıcı tanı sınıfları yoktur. Bulgular klinik tanı performansı olarak yorumlanmamalıdır.

Toplam çalışma süresi: 2.3 dakika.

AŞAMA 3 burada sona erer; özgün model geliştirmeye geçmeden araştırmacı onayı gerekir.
