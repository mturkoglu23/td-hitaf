# Protokol Duyarlılığı Sonuçları

Aynı sabit stacking modeli farklı değerlendirme protokollerinde çalıştırılmıştır. `Leaky` ve `split_shopping` sonuçları geçerli performans tahmini değildir.

| Protokol | Accuracy | ROC-AUC | Balanced accuracy | Macro-F1 | Ortalama hata / test N | Geçerlilik |
|---|---:|---:|---:|---:|---:|---|
| holdout_70_30_honest | 0.755 ± 0.000 | 0.885 | 0.754 | 0.754 | 13.0 / 53.0 | Dürüst fakat sınırlı |
| holdout_70_30_leaky | 0.774 ± 0.000 | 0.882 | 0.775 | 0.773 | 12.0 / 53.0 | Geçersiz/iyimser |
| holdout_80_20_honest | 0.686 ± 0.000 | 0.791 | 0.685 | 0.685 | 11.0 / 35.0 | Dürüst fakat sınırlı |
| holdout_80_20_leaky | 0.743 ± 0.000 | 0.804 | 0.743 | 0.743 | 9.0 / 35.0 | Geçersiz/iyimser |
| cv5_honest | 0.845 ± 0.056 | 0.933 | 0.844 | 0.844 | 5.4 / 34.8 | Dürüst fakat sınırlı |
| cv5_leaky | 0.879 ± 0.032 | 0.953 | 0.879 | 0.879 | 4.2 / 34.8 | Geçersiz/iyimser |
| repeated_10x5_honest | 0.859 ± 0.014 | 0.937 | 0.859 | 0.859 | 24.5 / 174.0 | Dürüst fakat sınırlı |
| split_shopping_100x_80_20 | 0.971 ± 0.000 | 1.000 | 0.972 | 0.971 | 1.0 / 35.0 | Geçersiz/iyimser |
| hitaf_nested_reference | 0.901 ± 0.013 | 0.960 | 0.901 | 0.901 | 17.2 / 174.0 | Geçerli ana karşılaştırma |

## Split-shopping deneyi

100 aday 80/20 bölüm arasından test sonucu görüldükten sonra seçilen en iyi seed **32**; accuracy **0.971**, ROC-AUC **1.000**, hata **1/35**.

Bu değer model seçimi sırasında test etiketlerinin dolaylı kullanılmasıyla elde edilmiştir ve yayınlanabilir genelleme performansı değildir.

Yüz farklı dürüst-preprocessing bölümünün ortalama accuracy'si **0.849**, SD değeri **0.062** ve min–maks aralığı **0.686–0.971** olmuştur. Üç farklı seed %97.14 accuracy üretirken, aynı sabit model başka bölümlerde %68.57'ye kadar düşmüştür. Bu dağılım, tek bir holdout sonucunun model kalitesinden çok test bölümünün zorluğunu da yansıtabildiğini gösterir.

## Protokol etkisinin büyüklüğü

- 70/30 holdout'ta full-data ANOVA accuracy'yi %75.5'ten %77.4'e çıkardı: **+1.9 yüzde puanı**.
- 80/20 holdout'ta full-data ANOVA accuracy'yi %68.6'dan %74.3'e çıkardı: **+5.7 yüzde puanı**.
- 5-fold değerlendirmede full-data ANOVA accuracy'yi %84.5'ten %87.9'a, AUC'yi 0.933'ten 0.953'e çıkardı.
- Split-shopping ile ortalama %84.9 olan 80/20 accuracy, yalnız en iyi test bölümü seçilerek %97.1 olarak raporlanabilir hale geldi: **+12.3 yüzde puanı**.
- Buna karşılık önceden kilitlenmiş nested HiTAF bütün katılımcıları her tekrarda held-out değerlendirerek %90.1 accuracy ve 0.960 AUC verdi.

## Bilimsel yorum

- Tek holdout sonuçları test bölümüne yüksek ölçüde duyarlıdır.
- Full-data ANOVA, test etiketlerinden özellik seçimine bilgi taşıdığı için iyimserdir.
- Çok sayıda test bölümü arasından en yüksek sonucu seçmek, preprocessing her bölümde dürüst olsa bile test-set overfitting oluşturur.
- Ana sonuç olarak yalnız önceden kilitlenmiş tekrarlı nested HiTAF kullanılmalıdır.
- Bu deney yüksek accuracy bildiren belirli bir çalışmada mutlaka test-seed seçimi veya leakage bulunduğunu kanıtlamaz; yalnız aynı büyüklükteki sonuçların bu protokol kusurlarıyla kolayca oluşabildiğini gösterir.

Çalışma süresi: 4.9 dakika.
