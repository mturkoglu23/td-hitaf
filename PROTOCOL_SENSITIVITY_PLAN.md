# Protokol Duyarlılığı — Kilitlenmiş Deney Planı

## Amaç

Aynı sabit stacking modelinin yalnız değerlendirme protokolü değiştirilerek ne kadar farklı accuracy üretebildiğini ölçmek ve literatürdeki %96–100 sonuçların olası protokol bağımlılığını deneysel olarak göstermek.

## Sabit model

- Median imputation.
- ANOVA SelectKBest, `k=90`.
- StandardScaler.
- Taban modeller: Logistic Regression, SVM-RBF, Random Forest ve XGBoost.
- OOF Stacking, final Logistic Regression.
- Hiperparametre araması yapılmaz; model bütün protokollerde aynıdır.

## Protokoller

1. `holdout_70_30_honest`: stratified 70/30, seed 42; preprocessing yalnız eğitimde.
2. `holdout_70_30_leaky`: aynı bölüm; ANOVA ve preprocessing bütün etiketli veri üzerinde bölümden önce.
3. `holdout_80_20_honest`: stratified 80/20, seed 42; preprocessing yalnız eğitimde.
4. `holdout_80_20_leaky`: aynı bölüm; ANOVA bütün veri üzerinde.
5. `cv5_honest`: 5-fold stratified CV; pipeline her eğitim katında yeniden fit edilir.
6. `cv5_leaky`: ANOVA/preprocessing bütün veri üzerinde bir kez fit edilip sonra 5-fold uygulanır.
7. `repeated_10x5_honest`: 10 tekrar × 5-fold; sabit pipeline fold içinde fit edilir.
8. `split_shopping_100x_80_20`: 100 farklı stratified 80/20 bölüm, her bölümde preprocessing dürüst; test accuracy'si en yüksek seed sonradan seçilir. Bu protokol **geçersiz ve iyimser** olup yalnız test-bölmesi seçme yanlılığını göstermek içindir.
9. `hitaf_nested_reference`: önceki 10×5/3 nested HiTAF sonucu; yeni hesap yapılmadan karşılaştırma tablosuna eklenir.

## Yorum kuralı

- Ana bilimsel sonuç nested HiTAF olarak kalır.
- Leaky veya split-shopping sonuçları model başarısı olarak sunulamaz.
- Tek holdout sonuçları yalnız bölme duyarlılığı örneğidir.
- Sonuç görülerek seed, özellik sayısı veya model ayarı değiştirilmeyecektir.
