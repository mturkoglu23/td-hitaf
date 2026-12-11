# TD-HiTAF v2 Sonuçları

## Ana performans

| Model | Accuracy | Balanced accuracy | ROC-AUC | PR-AUC | Sensitivity | Specificity | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| td_hitaf | 0.913 | 0.913 | 0.977 | 0.979 | 0.907 | 0.919 | 0.064 |
| no_global_fixed_locked | 0.919 | 0.919 | 0.977 | 0.979 | 0.915 | 0.924 | 0.064 |

## Kilitli başarı kararı

TD-HiTAF − sabit eşikli no_global balanced accuracy farkı: **-0.0063 ± 0.0089**, %95 tekrar-aralığı **[-0.0127, +0.0001]**.

- Balanced accuracy > 0.919068: **Hayır**.
- Accuracy > 0.918966: **Hayır**.
- ROC-AUC ≥ 0.975085: **Evet**.
- Ortalama BA farkı pozitif: **Hayır**.

## Eşik davranışı

Dış katlarda öğrenilen eşiklerin ortalaması **0.525**, standart sapması **0.089**, aralığı **0.29–0.68** olmuştur.

Eşikler yalnız outer-training cross-fitted tahminlerinden öğrenilmiştir. Outer-test etiketleri eşik veya model seçiminde kullanılmamıştır.

Eşik değişkenliği yüksektir: 50 dış katta 0,29–0,68 aralığı oluşmuştur. Aynı olasılık skorlarına uygulanan adaptif eşik accuracy'yi **0.9190'dan 0.9126'ya**, balanced accuracy'yi **0.9191'den 0.9128'e** düşürmüştür. Dolayısıyla küçük DARWIN kohortunda inner-CV eşik optimizasyonu kararlı biçimde genellenmemiştir.

## Araştırma kararı

TD-HiTAF'ın adaptif eşik sürümü ana model olarak seçilmemelidir. En güçlü sade aday, görev+descriptor uzmanları ve sabit 0,5 eşiği kullanan `no_global_fixed_locked` yapısıdır: accuracy **0.919**, ROC-AUC **0.977**. Yeni eşik taraması yapılmamalıdır.

## Sınır

Mimari önceki ablasyonun dış sonuçları görüldükten sonra seçildiği için bu çalışma bağımsız doğrulama değildir; aynı DARWIN kohortu üzerindeki keşifsel v2 sonucudur.

Toplam çalışma süresi: 58.1 dakika.

TD-HiTAF deneyi burada tamamlanmıştır; sonuç görülerek ek eşik veya model denenmemiştir.
