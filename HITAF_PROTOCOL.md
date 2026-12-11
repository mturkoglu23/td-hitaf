# HiTAF-AD — Kilitlenmiş Deney Protokolü

## Amaç

HiTAF-AD'nin amacı, görev yapısını kullanan özgün bir fusion modeliyle leakage-kontrollü 25-görev Random Forest baseline'ının ROC-AUC performansını geçmektir.

## Mimari

1. **Global kol:** 450 özellik üzerinde Logistic Regression, SVM-RBF, Random Forest ve XGBoost.
2. **Görev kolu:** Her biri 18 özellik içeren 25 görev için ayrı Random Forest olasılıkları.
3. **Reliability özellikleri:** Global modeller arası uyuşmazlık, görev modelleri arası uyuşmazlık, global–görev olasılık farkı, marj ve oy oranları.
4. **Fusion/gating:** Yalnız dış eğitim katındaki OOF taban tahminlerle öğrenilen düzenlileştirilmiş Logistic Regression veya düşük derinlikli HistGradientBoosting. İki fusion ailesi arasındaki seçim yalnız dış eğitim katında yapılır.

## Doğrulama

- 10 tekrar × 5 dış stratified fold.
- Dış eğitim içinde 3-fold OOF taban tahmin üretimi ve meta-model seçimi.
- Preprocessing, özellik seçimi, global hiperparametre seçimi ve fusion seçimi dış testten tamamen ayrıdır.
- Katılımcı ID'si kullanılmaz.
- Bütün yöntemler aynı dış katılımcı bölmelerinde karşılaştırılır.

## Önceden belirlenen başarı kriterleri

1. HiTAF-AD ortalama ROC-AUC değeri 25-görev Random Forest'ın 0.942346 değerini aşmalıdır.
2. Tekrar-düzeyi eşleştirilmiş ortalama ROC-AUC farkı pozitif olmalıdır.
3. Güçlü üstünlük iddiası için farkın tekrar-düzeyi %95 t-aralığının alt sınırı da sıfırın üzerinde kalmalıdır.
4. Accuracy ve balanced accuracy için hedef 0.90 veya üzeridir; ancak birincil karar ölçütü ROC-AUC'dir.

Bu kriterler ve mimari dış test sonuçları görülmeden önce kilitlenmiştir. Başarısız sonuçlar da değiştirilmeden raporlanacaktır.
