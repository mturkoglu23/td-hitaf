# AŞAMA 6 — StaR-HiTAF ve Ablasyon Sonuçları

## Ana sonuçlar

| Model | ROC-AUC | Accuracy | Balanced accuracy | Macro-F1 | PR-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|
| star_hitaf | 0.960 [0.956, 0.963] | 0.880 | 0.880 | 0.880 | 0.966 | 0.083 |
| hitaf_ad_locked | 0.960 [0.951, 0.969] | 0.901 | 0.901 | 0.901 | 0.963 | 0.077 |
| no_stability | 0.960 [0.956, 0.964] | 0.882 | 0.881 | 0.881 | 0.966 | 0.083 |
| no_task_experts | 0.929 [0.925, 0.934] | 0.849 | 0.849 | 0.849 | 0.931 | 0.108 |
| no_global_experts | 0.950 [0.942, 0.958] | 0.871 | 0.871 | 0.871 | 0.951 | 0.107 |
| no_dynamic_gate | 0.960 [0.955, 0.964] | 0.877 | 0.877 | 0.877 | 0.965 | 0.083 |

## Kilitlenmiş başarı kararı

StaR-HiTAF − HiTAF ROC-AUC farkı: **-0.0001 ± 0.0128**, %95 tekrar-aralığı **[-0.0092, +0.0091]**.

- Ortalama AUC > 0.959788: **Hayır**.
- Ortalama fark pozitif: **Hayır**.
- Fark aralığı alt sınırı > 0: **Hayır**.
- Accuracy ≥ 0.90: **Hayır**.
- Balanced accuracy ≥ 0.90: **Hayır**.
- AUC SD ≤ 0.012891: **Evet**.
- Brier ≤ 0.077078: **Hayır**.

## Ablasyon yorumu

- `no_stability`: ana modele göre ROC-AUC farkı +0.0001.
- `no_task_experts`: ana modele göre ROC-AUC farkı -0.0302.
- `no_global_experts`: ana modele göre ROC-AUC farkı -0.0096.
- `no_dynamic_gate`: ana modele göre ROC-AUC farkı -0.0002.

## Bulguların yorumu

- StaR-HiTAF ortalama ROC-AUC'yi artırmamıştır; HiTAF ile fark pratik olarak sıfırdır (−0.0001).
- Tekrar-düzeyi ROC-AUC SD değeri 0.0129'dan 0.0048'e düşmüştür; göreli azalma %62.8'dir. Bu nedenle kararlılık hedefi başarılmış, performans artışı hedefi başarılmamıştır.
- PR-AUC +0.003 artmış; buna karşılık accuracy −0.021 düşmüş ve Brier 0.006 kötüleşmiştir. Robust simplex fusion daha kararlı sıralama üretmiş fakat 0.5 karar eşiği ve olasılık kalitesi bakımından HiTAF'ın gerisinde kalmıştır.
- `no_stability`, ana modelden 0.0001 daha yüksek AUC vermiştir. Ana model 50 dış katın yalnız 6'sında `no_stability` varyantını geçmiş, 33 katta sonuçlar eşit kalmıştır. Stability cezası performans artışının kaynağı değildir.
- Görev uzmanları çıkarıldığında AUC 0.0302, global uzmanlar çıkarıldığında 0.0096 düşmüştür. İki ölçekli task/global yapı deneysel olarak desteklenmiştir.
- Dynamic gate kaldırıldığında AUC yalnız 0.0002 düşmüştür; ana model gate'siz varyantı 50 katın yalnız 10'unda geçmiştir. Gate'in ek katkısı bu deneyde güçlü biçimde desteklenmemiştir.
- İç seçim 50 katın 42'sinde düşük varyans cezasını, 31'inde düşük consensus cezasını ve 32'sinde en düşük gate karışımını seçmiştir. Veri, daha agresif düzenleme veya gating yerine daha sade fusion'ı tercih etmiştir.

## Araştırma kararı

StaR-HiTAF, HiTAF'ın yerine daha yüksek performanslı nihai model olarak seçilmemelidir. En iyi performans adayı hâlâ HiTAF-AD'dir (ROC-AUC 0.960, accuracy/balanced accuracy 0.901). StaR-HiTAF ise performans–kararlılık değiş tokuşunu gösteren başarılı bir yöntemsel deney ve negatif/karma ablasyon bulgusu olarak korunmalıdır.

Aynı 174 kişi üzerinde yeni mimarileri sonuçlara göre tekrar tekrar denemek çalışma-düzeyi aşırı uyum riskini büyütecektir. Bir sonraki güvenilir performans artışı, yeni/bağımsız veri veya önceden kilitlenmiş dış doğrulama olmadan güçlü bir üstünlük iddiasına dönüştürülmemelidir.

## Bilimsel sınırlar

- Bütün yöntemler aynı 174 kişilik DARWIN kohortunda geliştirilmiştir; dış doğrulama yoktur.
- Önceki deney sonuçları görüldükten sonra tasarlanan bu aşama, kilitli nested protokole rağmen çalışma-düzeyi adaptif iyimserlik taşıyabilir.
- Kararlılık düzenleme ve robust fusion genel ML literatüründe vardır; potansiyel katkı DARWIN'e özgü task/global uzman, branch-balance ve reliability-gate bileşimidir.
- Klinik tanı veya genellenebilir tarama iddiası kurulamaz.

Çalışma süresi: 61.8 dakika.

AŞAMA 6 burada sona erer; sonuç görülerek yeni deney başlatılmamıştır.
