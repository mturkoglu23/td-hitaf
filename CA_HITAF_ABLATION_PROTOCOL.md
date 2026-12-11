# CA-HiTAF — Kilitlenmiş Ablasyon ve Hata Analizi Protokolü

## Amaç

CA-HiTAF'ın performans artışının global, görev ve özellik-ekseni (descriptor) dallarından hangilerine bağlı olduğunu belirlemek; held-out tahminlerdeki hata yoğunlaşmasını betimlemek.

## Kilitli varyantlar

1. `ca_hitaf_full`: global + görev + descriptor uzmanları.
2. `no_descriptor`: global + görev uzmanları.
3. `no_task`: global + descriptor uzmanları.
4. `no_global`: görev + descriptor uzmanları.
5. `descriptor_only`: yalnız 18 descriptor uzmanı.

Her varyant aynı elastic-net fusion ailesini ve aynı hiperparametre ızgarasını kullanır. Karar eşiği 0,5 olarak sabittir.

## Değerlendirme

- 10 tekrar × 5-fold stratified outer CV; seed 42–51.
- Her dış katta 3-fold inner CV.
- Bütün uzman tahminleri outer-training içinde out-of-fold üretilir.
- Hiperparametreler yalnız outer-training verisinde ROC-AUC ile seçilir.
- Birincil karşılaştırma: `ca_hitaf_full − no_descriptor` tekrar-düzeyi eşleştirilmiş ROC-AUC farkı.
- İkincil karşılaştırmalar: diğer dalların çıkarılmasıyla ROC-AUC, accuracy, balanced accuracy, PR-AUC ve Brier değişimleri.

## Hata analizi

Her katılımcı için on held-out tahminden şunlar hesaplanacaktır:

- Yanlış sınıflandırılma oranı.
- Ortalama olasılık ve standart sapması.
- Ortalama karar marjı.
- Varyantlar arası hata oranları ve uyuşmazlık.

Analiz betimleyicidir. Katılımcı kimlikleri veya outer-test hata örüntüleri bu aşamada model/özellik/eşik seçmek için kullanılmayacaktır.

## Karar kuralı

Descriptor dalının katkısı, `full − no_descriptor` ortalama AUC farkı pozitifse desteklenmiş sayılır; %95 tekrar-aralığının alt sınırı da pozitifse güçlü destek olarak raporlanır. Sonuç ne olursa olsun yeni ayar denenmeden kaydedilir.

