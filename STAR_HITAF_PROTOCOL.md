# AŞAMA 6 — StaR-HiTAF Kilitlenmiş Protokolü

## Amaç

StaR-HiTAF, HiTAF-AD'nin task/global uzman mimarisini korurken fusion ağırlıklarını yalnız ortalama iç performansa göre değil, katlar arası kayıp ve ağırlık kararlılığına göre de optimize eder.

## Model

- 4 global uzman: Logistic Regression, SVM-RBF, Random Forest, XGBoost.
- 25 görev uzmanı: görev başına 18 özellikli Random Forest.
- Uzman olasılıklarının logit değerleri negatif olmayan ve toplamı 1 olan fusion ağırlıklarıyla birleştirilir.
- Global ve görev kollarının her biri için en az %10 toplam ağırlık hedefleyen branch-balance cezası uygulanır.
- Amaç fonksiyonu: ortalama log-loss + kat-kaybı varyansı + fold-specific ağırlıklardan uzaklık + Brier cezası + hafif L2 cezası.
- Reliability gate; global ve görev kollarının marj/uzman-uyuşmazlık oranlarına göre iki kolu katılımcı düzeyinde birleştirir.

## Dış test görülmeden kilitlenen adaylar

- Kayıp-varyansı katsayısı: `{0.25, 0.75}`.
- Ağırlık-consensus katsayısı: `{0.05, 0.20}`.
- Brier katsayısı: `0.10`.
- Gate karışım katsayısı: `{0.10, 0.25, 0.50}`.
- Gate eğimi: `{1.0, 2.0}`.
- İç seçim iki aşamalıdır: önce dört kararlılık-katsayısı çifti static fusion ile, ardından seçilen robust ağırlıklar üzerinde altı gate çifti değerlendirilir. Her iki aşamada ölçüt ortalama ROC-AUC − `0.25 ×` katlar arası ROC-AUC SD'dir. Bu hesaplama düzeni ilk smoke test hiçbir dış sonuç üretmeden, yalnız uygulanabilir çalışma süresi için kilitlenmiştir.

## Doğrulama

- Aynı 10 tekrar × 5 dış stratified fold; dış eğitimde 3-fold OOF uzman tahminleri.
- Bütün ağırlık, katsayı ve gate seçimleri dış eğitim içinde yapılır.
- Dış test etiketi hiçbir seçimde kullanılmaz.

## Kilitlenmiş başarı ölçütleri

- Birincil: StaR-HiTAF ROC-AUC > HiTAF-AD ROC-AUC 0.959788.
- Eşleştirilmiş tekrar-düzeyi ortalama AUC farkı pozitif olmalıdır.
- Güçlü üstünlük için farkın %95 t-aralığı alt sınırı > 0 olmalıdır.
- Accuracy ve balanced accuracy ≥ 0.90.
- Tekrar-düzeyi AUC SD ≤ 0.012891.
- Brier ≤ 0.077078.

## Onaylanan ablasyonlar

1. `no_stability`: kayıp-varyansı ve ağırlık-consensus cezaları kaldırılır.
2. `no_task_experts`: yalnız dört global uzman kullanılır.
3. `no_global_experts`: yalnız 25 görev uzmanı kullanılır.
4. `no_dynamic_gate`: robust static fusion kullanılır.

Bu protokol sonuç görülerek değiştirilmeyecektir.
