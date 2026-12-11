# Zorunlu Kontrol Deneyleri

## Amaç ve kapsam

Bu deney paketi, TD-HiTAF için hakem değerlendirmesinde kritik görülen üç soruyu yanıtlamak üzere önceden sabitlenmiş protokollerle yürütüldü:

1. Görev ve tanımlayıcı kolları birbirini gerçekten tamamlıyor mu?
2. Elde edilen kazanç yalnızca herhangi bir heterogeneous stacking yaklaşımından mı kaynaklanıyor?
3. Semantik görev–tanımlayıcı gruplaması, aynı boyut ve uzman sayısına sahip rastgele özellik gruplarından daha iyi mi?

Tüm karşılaştırmalar DARWIN üzerindeki aynı 10 tekrar × 5 dış katı (seed 42–51) kullandı. Uzman OOF tahminleri ve fusion öğrenimi yalnızca dış-eğitim verisinde üretildi. Karar eşiği 0.5 olarak sabit tutuldu. Test katları özellik gruplaması, hiperparametre seçimi veya model seçimi için kullanılmadı.

## Deney 1: Tam bileşen matrisi

Önceki bileşen analizine eksik olan `task_only` kolu eklendi. Böylece altı yapı aynı dış katlarda değerlendirildi.

| Yapı | Tekrar accuracy, ort. ± SS | Tekrar ROC-AUC, ort. ± SS | Katılımcı ROC-AUC |
|---|---:|---:|---:|
| Global + task + descriptor | 0.914 ± 0.011 | 0.976 ± 0.005 | 0.9820 |
| Global + task | 0.905 ± 0.014 | 0.961 ± 0.005 | 0.9708 |
| Global + descriptor | 0.903 ± 0.013 | 0.967 ± 0.006 | 0.9720 |
| Task + descriptor (TD-HiTAF) | **0.919 ± 0.011** | **0.977 ± 0.005** | **0.9822** |
| Task only | 0.906 ± 0.013 | 0.967 ± 0.006 | 0.9741 |
| Descriptor only | 0.908 ± 0.013 | 0.968 ± 0.006 | 0.9741 |

Katılımcıların 10 held-out olasılığı ortalandıktan sonra yapılan önceden tanımlı eşleştirilmiş karşılaştırmalarda:

| Referans – karşılaştırıcı | ΔAUC | %95 bootstrap aralığı | Ham permütasyon p | Holm p |
|---|---:|---:|---:|---:|
| Full – global+task | +0.0112 | [0.0025, 0.0222] | 0.0011 | 0.0077 |
| Full – global+descriptor | +0.0100 | [0.0009, 0.0237] | 0.0025 | 0.0150 |
| Full – task+descriptor | -0.0001 | [-0.0029, 0.0026] | 0.8737 | 0.8737 |
| Task+descriptor – task only | +0.0081 | [0.0005, 0.0174] | 0.0285 | 0.1140 |
| Task+descriptor – descriptor only | +0.0081 | [0.0008, 0.0188] | 0.0050 | 0.0250 |
| Global+task – task only | -0.0033 | [-0.0091, 0.0016] | 0.2796 | 0.5591 |
| Global+descriptor – descriptor only | -0.0021 | [-0.0054, 0.0004] | 0.0989 | 0.2967 |

Sonuç, task ve descriptor kollarının birlikte kullanılmasının her tek kola göre daha yüksek nokta AUC verdiğini gösteriyor. Bununla birlikte task-only karşılaştırması sekiz planlı test için Holm düzeltmesinden sonra anlamlı kalmadı. Dolayısıyla güçlü bir “iki kolun her biri bağımsız ve zorunlu katkı sağlar” iddiası kurulmamalıdır. Descriptor-only karşılaştırması düzeltilmiş analizde desteklendi. Global kol ise hiçbir eşlenmiş bağlamda ek AUC sağlamadı; iki semantik kolla birlikte kullanıldığında ΔAUC yaklaşık sıfırdı.

## Deney 2: Eşit koşullu generic tuned stacking

LR, RBF-SVM, RF ve XGBoost taban modellerinden oluşan generic stacking karşılaştırıcısında her dış-eğitim katı içinde üç katlı meta-OOF üretildi; her meta-eğitim alt katında taban model hiperparametreleri ayrıca üç katlı grid search ile seçildi. Böylece taban olasılıkları da tam cross-fitted olarak üretildi.

| Model | Tekrar accuracy, ort. ± SS | Tekrar ROC-AUC, ort. ± SS | Katılımcı accuracy | Katılımcı ROC-AUC |
|---|---:|---:|---:|---:|
| Generic tuned stacking | 0.848 ± 0.011 | 0.926 ± 0.015 | 0.862 | 0.9446 |
| TD-HiTAF | 0.919 ± 0.011 | 0.977 ± 0.005 | 0.914 | 0.9822 |

TD-HiTAF ile generic stacking arasındaki katılımcı AUC farkı +0.0375 idi (%95 bootstrap aralığı 0.0182–0.0608; ham permütasyon p=0.0001; sekiz planlı karşılaştırma için Holm p=0.0008). Accuracy farkı +0.0517 idi; McNemar ham p=0.0225, fakat Holm sonrası p=0.1797 oldu. Bu sonuç, kazancın yalnızca “birkaç güçlü taban modeli stack etmekten” kaynaklanmadığını destekliyor.

## Deney 3: Boyut eşlemeli rastgele gruplama kontrolü

Her rastgele kontrol iki bağımsız, eksiksiz özellik bölümü kullandı:

- 25 grup × 18 özellik: görev kolunun grup sayısı ve boyutuyla eşleşir.
- 18 grup × 25 özellik: tanımlayıcı kolunun grup sayısı ve boyutuyla eşleşir.

Her dalda 450 özelliğin tamamı tam bir kez kullanıldı. Uzman türü, ağaç sayısı, iç OOF yapısı, fusion grid'i, dış katlar ve eşik TD-HiTAF ile aynı tutuldu. Önceden belirlenen 20 bağımsız rastgele bölümün tamamı çalıştırıldı; her bölüm 1.740 held-out tahmin ve 50 dış kat içeriyor. Toplam 34.800 rastgele-kontrol held-out tahmini üretildi.

### Tekrar düzeyi

| Ölçüt | TD-HiTAF | 20 rastgele bölümün ortalaması ± bölümler arası SS | Rastgele min–maks |
|---|---:|---:|---:|
| Accuracy | 0.919 | 0.892 ± 0.005 | 0.882–0.900 |
| ROC-AUC | 0.977 | 0.956 ± 0.005 | 0.948–0.967 |
| Brier | 0.064 | 0.086 ± 0.007 | 0.071–0.103 |
| ECE | 0.063 | 0.075 ± 0.017 | 0.054–0.126 |

### Katılımcı düzeyi

Katılımcıların 10 held-out olasılığı ortalandığında TD-HiTAF AUC=0.9822 ve accuracy=0.9138 verdi. Rastgele bölümlerde AUC ortalaması 0.9682±0.0035 (0.9630–0.9758), accuracy ortalaması 0.8977±0.0092 (0.8793–0.9138) idi.

Yirmi rastgele bölümün hiçbiri semantik modelin AUC değerine ulaşmadı. Düzeltilmiş ampirik tek yönlü olasılık `(1 + #random >= semantic) / (20 + 1)` ile 0.0476 oldu. Accuracy için bir rastgele bölüm TD-HiTAF'a eşit olduğu için ampirik değer 0.0952 idi.

Median-AUC rastgele bölüme karşı ΔAUC +0.0136 (%95 aralık 0.0032–0.0264; eşleştirilmiş permütasyon p=0.0067) idi. En iyi rastgele bölüme karşı fark +0.0063 olmakla birlikte aralık sıfırı içerdi ([-0.0015, 0.0157], p=0.0962). Bu iki bulgu birlikte yorumlanmalıdır: dağılım düzeyinde semantik gruplama 20/20 bölümün üzerinde yer aldı, fakat en güçlü tek rastgele bölüme karşı fark ayrı eşleştirilmiş testte kesin değildi. Bu nedenle “semantik gruplama her olası rastgele bölümden üstündür” iddiası kurulamaz.

## Bilimsel yorum

Yeni deneyler makalenin ana yöntem iddiasını belirgin biçimde güçlendirdi:

- Generic stacking, TD-HiTAF düzeyine ulaşmadı; kazanç genel stacking etkisiyle açıklanamadı.
- Semantik task–descriptor düzeni, önceden belirlenmiş 20 boyut-eşlemeli rastgele bölümün tamamından daha yüksek katılımcı AUC verdi.
- Global 450-özellik kolunun gereksiz olduğu temiz eşleştirilmiş karşılaştırmalarla doğrulandı.
- İki semantik kolun birlikte kullanımı her tek kola göre daha yüksek nokta AUC verdi; ancak task-only karşılaştırmasının Holm sonrası anlamsız kalması nedeniyle tamamlayıcılık iddiası ölçülü kurulmalıdır.

Bu deneyler dış kohort eksikliğini veya aynı DARWIN kohortunda yapılan mimari geliştirme yanlılığını ortadan kaldırmaz. Sonuçlar, semantik gruplamanın DARWIN'in düzenli 25×18 tablosunda yararlı olduğuna dair iç kanıt sağlar; klinik genellenebilirlik, erken tanı veya farklı veri şemalarında evrensel üstünlük göstermez.

## Üretilen dosyalar

- `results/ca_hitaf_factorial/`: tam bileşen matrisi tahminleri ve özetleri.
- `results/generic_tuned_stack/`: nested/cross-fitted generic stacking sonuçları.
- `results/random_grouping_controls/partition_001`–`partition_020`: rastgele bölüm manifestleri, tahminleri ve metrikleri.
- `results/essential_controls/participant_level_performance.csv`: tüm modellerin katılımcı düzeyi metrikleri.
- `results/essential_controls/planned_paired_comparisons.csv`: planlı eşleştirilmiş testler ve Holm düzeltmeleri.
- `results/essential_controls/random_partition_performance.csv`: 20 rastgele bölümün performans dağılımı.
- `results/essential_controls/random_partition_paired_checks.csv`: median ve en iyi rastgele bölüm kontrolleri.
- `results/essential_controls/semantic_vs_random_grouping.png`: rastgele kontrol dağılımı.
- `scripts/run_generic_tuned_stack.py`, `scripts/run_random_grouping_control.py`, `scripts/analyze_essential_controls.py`: yeniden üretim kodları.
