# TD-HiTAF — Kilitlenmiş v2 Protokolü

## Gerekçe

CA-HiTAF ablasyonunda descriptor ve görev dallarının pozitif katkısı desteklenmiş, global dalın ek katkısı desteklenmemiştir. `no_global` varyantı accuracy 0,9190 ve ROC-AUC 0,9771 üretmiştir. TD-HiTAF, bu bulgudan hareketle yalnız görev ve descriptor uzmanlarını kullanır.

## Mimari

- 25 görev uzmanı: görev başına 18 özellikli Random Forest.
- 18 descriptor uzmanı: aynı ölçümün 25 görevdeki değerlerini kullanan Random Forest.
- Elastic-net lojistik fusion.
- Fusion girdileri: uzman logitleri, iki aileye ait özetler ve aileler arası olasılık uyuşmazlığı.
- Fusion hiperparametreleri outer-training içindeki 3-fold CV ile ROC-AUC üzerinden seçilir.

## Cross-fitted karar eşiği

Seçilen fusion modeli outer-training özelliklerinde ayrı bir stratified 3-fold `cross_val_predict` ile değerlendirilir. 0,25–0,75 arasındaki 51 aday eşikten balanced accuracy'yi en çok artıran eşik seçilir; eşitlikte 0,5'e en yakın eşik tercih edilir. Eşik dış test tahminleri görülmeden kilitlenir.

## Değerlendirme

- 10 tekrar × 5-fold stratified outer CV, seed 42–51.
- Uzman tahminleri outer-training içinde out-of-fold üretilir.
- Aynı dış katlar ve aynı metrikler kullanılır.
- Karşılaştırıcı: ablasyondaki sabit 0,5 eşikli `no_global` tahminleri.

## Başarı ölçütleri

- Birincil: balanced accuracy > 0,919068.
- Accuracy > 0,918966.
- ROC-AUC'nin 0,977085 değerinden 0,002'den fazla düşmemesi.
- Eşleştirilmiş tekrar-düzeyi balanced accuracy farkının ortalamasının pozitif olması.

`no_global` mimarisi önceki dış sonuçlar görüldükten sonra seçildiği için bu deney bağımsız doğrulama değildir. Sonuç, aynı kohort üzerinde keşifsel v2 geliştirmesi olarak raporlanacaktır.

