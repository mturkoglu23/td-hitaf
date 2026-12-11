# CA-HiTAF Sonuçları

## Ana performans

| Model | ROC-AUC | Accuracy | Balanced accuracy | Macro-F1 | PR-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|
| ca_hitaf | 0.976 [0.972, 0.979] | 0.914 | 0.914 | 0.914 | 0.978 | 0.065 |
| hitaf_ad_locked | 0.960 [0.951, 0.969] | 0.901 | 0.901 | 0.901 | 0.963 | 0.077 |

CA-HiTAF sensitivity **0.909**, specificity **0.919** ve precision **0.922** elde etti. Ortalama accuracy artışı **+1.26 yüzde puanı**, PR-AUC artışı **+0.0152** ve Brier azalması **-0.0118** oldu. Her tekrarda ortalama yaklaşık 15/174 katılımcı yanlış sınıflandırıldı.

## Kilitli başarı kararı

CA-HiTAF − kilitli HiTAF ROC-AUC farkı: **+0.0158 ± 0.0116**, %95 tekrar-aralığı **[+0.0075, +0.0241]**.

- ROC-AUC > 0.959788: **Evet**.
- Accuracy > 0.901149: **Evet**.
- Ortalama eşleştirilmiş AUC farkı pozitif: **Evet**.
- Fark aralığının alt sınırı pozitif: **Evet**.

## Yorum

Özellik-ekseni uzmanları kilitli HiTAF'ın birincil AUC sonucunu artırdı. Bununla birlikte aynı kohort üzerinde ardışık geliştirme yapıldığı için dış doğrulama olmadan üstünlük iddiası kurulamaz.

Fusion hiperparametreleri yalnız dış eğitim katında seçilmiş; dış test katları model veya eşik seçimine katılmamıştır.

## Literatür sonuçlarıyla ilişki

CA-HiTAF'ın **ROC-AUC değeri %97.6 düzeyine** ulaşmıştır; fakat **accuracy değeri %91.4'tür**. Bu iki metrik birbirinin yerine kullanılamaz. Dolayısıyla yöntem güçlü bir sıralama/ayrıştırma performansı göstermiş, ancak literatürde bildirilen %96–99 accuracy değerlerini güvenilir nested protokol altında yeniden üretmemiştir.

## Bilimsel sınırlar

- Sonuç 10×5 nested değerlendirmeye dayanır; bağımsız dış kohort doğrulaması değildir.
- Aynı DARWIN kohortu üzerinde ardışık modeller geliştirilmesi çalışma-düzeyi adaptif iyimserlik riski taşır.
- CA-HiTAF proje içinde yeni bir mimaridir; algoritmik özgünlük iddiası için task/feature-axis ve tensor-fusion literatürüne karşı ayrıca özgünlük denetimi gerekir.
- Ham görüntü veya kalem zaman serisi bulunmadığından yöntem yalnız hazır sayısal DARWIN özelliklerini kullanır.

Toplam çalışma süresi: 55.8 dakika.

Bu deney tamamlanmıştır; sonuç görülerek ek ayar veya yeni model çalıştırılmamıştır.
