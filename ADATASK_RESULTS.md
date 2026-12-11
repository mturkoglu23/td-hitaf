# AŞAMA 5 — AdaTask-AD Model Sonuçları

## Durum

Onaylanan AdaTask-AD yöntemi, dış testten tamamen ayrılmış görev modeli, görev maliyeti, masked meta-model, kişiye özgü görev sırası ve training-only durdurma eşiğiyle çalıştırıldı. Ablasyon veya özgün yöntem değişikliği yapılmadı.

## Protokol

- Veri: UCI DARWIN, 174 katılımcı, 25 görev × 18 özellik.
- Dış değerlendirme: 10 tekrar × 5 stratified fold; iç öğrenme: 3 fold.
- Her görevin 18 özelliği birlikte edinilen bir bloktur.
- Görev maliyeti dış eğitim katındaki normalize medyan `total_time` değeridir.
- Görev modelleri Random Forest; değişken görev maskelerini birleştiren meta-model düzenlileştirilmiş Logistic Regression'dır.
- Sıradaki görev, benzer eğitim katılımcılarındaki yerel sınıf ayırımı ve göreli maliyet kullanılarak seçilir.
- Durdurma eşiği dış eğitim OOF sonuçlarında, tam-görev meta-model AUC'sinden en fazla 0.02 kayıp koşulu altında maliyeti azaltacak biçimde seçilir.
- Dış test etiketi görev sırası, eşik, maliyet, model veya hiperparametre seçiminde kullanılmaz.

## Ana sonuçlar

| Model | ROC-AUC | Balanced accuracy | Macro-F1 | PR-AUC | Brier | Ortalama görev | Ortalama göreli maliyet | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adatask_ad | 0.934 [0.923, 0.945] | 0.900 | 0.900 | 0.928 | 0.083 | 12.13 | 30.0% | 86.6% |
| random_forest_25task | 0.942 [0.938, 0.946] | 0.853 | 0.853 | 0.945 | 0.107 | 25 | 100% | 100% |

Aralıklar aynı 174 katılımcının on tekrarındaki tekrar-düzeyi %95 t-aralıklarıdır; bağımsız dış-kohort güven aralığı değildir.

## Random Forest baseline ile eşleştirilmiş karşılaştırma

AdaTask-AD − 25-görev Random Forest ROC-AUC farkı: **-0.008 ± 0.015**, tekrar-düzeyi %95 aralık **[-0.019, +0.003]**.

Önceden belirlenen −0.02 marja göre ortalama fark kriteri: **sağlandı**.
Aralığın tamamının −0.02 üzerinde kalması biçimindeki daha katı kriter: **sağlandı**.

Bu karşılaştırma yöntem geliştirme ölçütüdür; klinik non-inferiority testi değildir.

## Öğrenilen politika özeti

### Dış katlarda seçilen durdurma eşikleri

| Eşik | Kat sayısı |
|---:|---:|
| 0.80 | 1 |
| 0.85 | 2 |
| 0.90 | 5 |
| 0.95 | 42 |

### En sık başlangıç görevleri

| Görev | Dış kat sayısı |
|---:|---:|
| 18 | 44 |
| 10 | 5 |
| 8 | 1 |

### Held-out katılımcılarda ilk görev

| Görev | Tahmin sayısı |
|---:|---:|
| 18 | 1531 |
| 10 | 174 |
| 8 | 35 |

## Bilimsel değerlendirme

- AdaTask-AD, 25-görev Random Forest'a göre ortalama ROC-AUC'de −0.008 farkla ortalama 12.13 görev ve toplam göreli maliyetin %30.0'ını kullandı.
- Görev sayısının medyanı 10, çeyrekler arası aralığı 6–18 görevdir.
- Kabul edilen tahminlerde hata %6.7, defer edilen tahminlerde %31.2'dir. Bu fark, çekimserlik mekanizmasının zor vakaları anlamlı biçimde yoğunlaştırdığını gösterir.
- Coverage kontrol grubunda %85.0, AD grubunda %88.2'dir; bu veri üzerinde belirgin sınıf kapsamı asimetrisi gözlenmemiştir.
- Ortalama marj ve tekrar-aralığı önceden belirlenen −0.02 eşiğini karşılasa da bazı dış katlarda AUC 0.748–0.814 düzeyine düşmüştür. Bu nedenle yöntem ortalama maliyet–performans hedefini karşılamış, fakat katlar arası kararlılık sorunu çözülmemiştir.
- Sonuç, aynı küçük kohortun tekrarlı yeniden örneklenmesine dayanır; dış doğrulama değildir.
- Görev maliyeti gerçek klinik süre değil, veri dosyasındaki eğitim-katı medyan `total_time` değerinden türetilen göreli vekildir.
- Retrospektif görev maskeleme, gerçek uygulamada görev sırasının katılımcı davranışını değiştirebilmesini modellemez.
- Coverage, eşiğe dış eğitimde ulaşan katılımcı oranıdır; defer edilen katılımcıların olasılıkları tam-kapsam performans hesabında yine saklanmıştır.
- Sonuçlar erken Alzheimer tanısı veya klinik kullanıma genellenmemelidir.

## Üretilen kayıtlar

- `predictions.csv`: her held-out katılımcının olasılığı, görev sırası, görev sayısı, maliyeti ve defer durumu.
- `fold_metrics.csv`: dış kat ölçütleri, seçilen eşik ve başlangıç görevi.
- `threshold_search.csv`: yalnız dış eğitim OOF verisindeki eşik seçim tabloları.
- `repetition_metrics.csv` ve `summary.csv`: tekrar ve özet sonuçlar.
- `paired_auc_difference.csv`: baseline ile tekrar-düzeyi eşleştirilmiş farklar.
- `run_config.json`: veri hash'i, ortam ve deney ayarları.

Toplam çalışma süresi: 41.2 dakika.

AŞAMA 5 burada sona erer. İleri deney veya ablasyon için araştırmacı onayı gerekir.
