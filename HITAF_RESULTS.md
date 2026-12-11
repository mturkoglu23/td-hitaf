# AŞAMA 5 — HiTAF-AD Sonuçları

## Kilitlenmiş yöntem

HiTAF-AD; dört global tabular model, 25 görev-düzeyi Random Forest ve OOF tabanlı reliability/fusion katmanından oluşur. Bütün seçimler dış eğitim katında yapılmış, dış test sonucu görülerek mimari değiştirilmemiştir.

## Ana performans

| Model | ROC-AUC | Accuracy | Balanced accuracy | Macro-F1 | Sensitivity | Specificity | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| hitaf_ad | 0.960 [0.951, 0.969] | 0.901 | 0.901 | 0.901 | 0.901 | 0.901 | 0.963 |
| random_forest_25task | 0.942 [0.938, 0.946] | 0.853 | 0.853 | 0.853 | 0.869 | 0.836 | 0.945 |

## Baseline üstünlük testi

HiTAF-AD − Random Forest tekrar-düzeyi ROC-AUC farkı: **+0.0174 ± 0.0162**, %95 t-aralığı **[+0.0058, +0.0290]**.

- Ortalama ROC-AUC baseline'ı geçti: **Evet**.
- Fark aralığının alt sınırı sıfırın üzerinde: **Evet**.
- Accuracy ≥ 0.90: **Evet**.
- Balanced accuracy ≥ 0.90: **Evet**.

Bu aralıklar aynı 174 katılımcının tekrarlarından türetilmiştir; bağımsız dış-kohort güven aralığı veya klinik üstünlük kanıtı değildir.

## Fusion seçimi

| Fusion ailesi | Seçildiği dış kat |
|---|---:|
| elastic_net_logistic | 48 |
| hist_gradient_gate | 2 |

## Karar

HiTAF-AD kilitlenmiş birincil ROC-AUC hedefini karşıladı. Bununla birlikte nihai yayın iddiası için dış doğrulama ve çalışma-düzeyi yeniden kullanım yanlılığı tartışılmalıdır.

Bu model, baseline ve AdaTask sonuçları görüldükten sonra aynı DARWIN kohortu üzerinde geliştirilmiştir. Nested CV dış-test sızıntısını önlese de veri kümesinin çalışma boyunca tekrar kullanılması yöntem-geliştirme düzeyinde iyimserlik oluşturabilir.

## Özgünlük denetimi

Odaklı tarama, DARWIN üzerinde task-aware stacking ve çok-seviyeli fusion yaklaşımlarının daha önce yayımlandığını göstermiştir:

- Saha ve ark. (2025), task-specific temsillerle LR/XGBoost/LightGBM/CatBoost tabanlı stacked ensemble ve Random Forest meta-sınıflandırıcı bildirmiştir (DOI: `10.1007/s13369-025-10702-z`).
- Yao ve ark. (2026), tensor/Tucker temsili, transfer learning ve karar düzeyi fusion içeren çok-seviyeli bir çerçeve önermiştir (DOI: `10.1016/j.inffus.2025.104112`).
- Rehman ve Mitra (2025), DARWIN için stacking ve task-aware özellik kullanımını içeren hibrit bir çerçeve yayımlamıştır (DOI: `10.3390/info16030249`).

Bu nedenle HiTAF-AD için şu aşamada **algoritmik olarak tamamen yeni** iddiası kurulamaz. Potansiyel farkı; 25 ayrı görev-olasılık uzmanını dört global modelle, explicit uyuşmazlık/reliability özetleri üzerinden ve 10×5/3 leakage-kontrollü OOF fusion protokolünde birleştirmesidir. Bu farkın yayın özgünlüğü sayılabilmesi için örtüşen çalışmaların tam yöntem akışları ve kodları ayrıca karşılaştırılmalıdır. Güvenli mevcut tanım: **özgünlük adayı, güçlü fakat henüz kanıtlanmamış integratif yöntem**.

## Sınırlar

- Tek, küçük ve retrospektif kohort; dış merkez doğrulaması yoktur.
- Demografik değişkenler ve ayırıcı tanı sınıfları yoktur.
- Görev yönergeleri ve ham sinyaller resmî UCI paketinde bulunmamaktadır.
- Klinik erken tanı veya genellenebilir tarama performansı iddia edilemez.

Toplam çalışma süresi: 27.1 dakika.

HiTAF-AD ana deney burada tamamlanır; sonuç görülerek yeni ayar denemek için ayrıca onay gerekir.
