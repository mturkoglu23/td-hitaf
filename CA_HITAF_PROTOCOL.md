# CA-HiTAF — Önceden Kilitlenmiş Deney Protokolü

## Hipotez

DARWIN tablosu iki doğal eksene sahiptir: 25 el yazısı görevi ve her görevde tekrar edilen 18 kinematik/dinamik ölçüm. HiTAF-AD yalnız görev eksenini açık uzmanlar olarak modeller. Aynı ölçümün görevler boyunca oluşturduğu örüntüleri ayrı uzmanlar olarak modellemek, dış test verisine dokunmadan ayırt edici ve tamamlayıcı bilgi sağlayabilir.

## Yöntem

**Cross-Axis HiTAF (CA-HiTAF)** üç uzman ailesini birleştirir:

1. Dört global uzman: Logistic Regression, RBF-SVM, Random Forest ve XGBoost.
2. Yirmi beş görev uzmanı: her biri bir görevin 18 özelliğini kullanan Random Forest.
3. On sekiz özellik-ekseni uzmanı: her biri aynı özellik türünün 25 görevdeki değerlerini kullanan Random Forest.

Uzman olasılıkları dış eğitim verisinde inner out-of-fold olarak üretilir. Elastic-net lojistik fusion; uzman logitleri, aile özetleri ve aileler arası uyuşmazlık değişkenlerini kullanır. Fusion hiperparametreleri yalnız dış eğitim katında seçilir. Karar eşiği 0,5 olarak sabittir; dış test sonucuna göre ayarlanmaz.

## Değerlendirme

- 10 tekrar × 5-fold stratified outer cross-validation.
- Her dış katta 3-fold inner cross-validation.
- Aynı seed dizisi: 42–51.
- Katılımcı kimliği tahmin değişkeni değildir.
- Bütün imputation, özellik seçimi, hiperparametre seçimi ve fusion dış eğitim verisiyle sınırlıdır.
- Birincil metrik: ROC-AUC.
- İkincil metrikler: accuracy, balanced accuracy, macro-F1, PR-AUC, sensitivity, specificity, Brier ve ECE.
- Kilitli karşılaştırıcı: HiTAF-AD (`results/hitaf/predictions.csv`).

## Başarı ölçütü

- Ortalama ROC-AUC > 0,959788.
- Ortalama accuracy > 0,901149.
- Tekrar-düzeyi eşleştirilmiş ROC-AUC farkının ortalaması pozitif.

Bu ölçütlerin karşılanmaması negatif deney olarak raporlanacaktır. Aynı DARWIN kohortu üzerinde ardışık yöntem geliştirme nedeniyle sonuçlar dış doğrulama olarak yorumlanmayacaktır.

