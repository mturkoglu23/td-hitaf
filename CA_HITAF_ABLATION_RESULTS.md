# CA-HiTAF Ablasyon ve Hata Analizi Sonuçları

## Ablasyon performansı

| Varyant | ROC-AUC | Accuracy | Balanced accuracy | PR-AUC | Brier | ΔAUC (full'a göre) |
|---|---:|---:|---:|---:|---:|---:|
| ca_hitaf_full | 0.976 | 0.914 | 0.914 | 0.978 | 0.065 | +0.0000 |
| no_descriptor | 0.961 | 0.905 | 0.905 | 0.963 | 0.077 | -0.0146 |
| no_task | 0.967 | 0.903 | 0.903 | 0.968 | 0.076 | -0.0082 |
| no_global | 0.977 | 0.919 | 0.919 | 0.979 | 0.064 | +0.0015 |
| descriptor_only | 0.968 | 0.908 | 0.908 | 0.968 | 0.075 | -0.0075 |

## Birincil descriptor katkısı

Full − no_descriptor tekrar-düzeyi ROC-AUC farkı: **+0.0146 ± 0.0084**, %95 t-aralığı **[+0.0086, +0.0205]**.

- Ortalama fark pozitif: **Evet**.
- Aralığın alt sınırı pozitif: **Evet**.

## Diğer dalların katkısı

- Görev dalı çıkarıldığında AUC **0.9756'dan 0.9674'e** düştü. Full − no_task farkı **+0.0082**, %95 tekrar-aralığı **[+0.0036, +0.0128]** oldu; görev dalı tamamlayıcı katkı sağlamaktadır.
- Yalnız descriptor uzmanları AUC **0.9681** elde etti. Full − descriptor_only farkı **+0.0075**, %95 tekrar-aralığı **[+0.0025, +0.0125]** oldu; fusion'daki diğer uzmanların birlikte ek katkısı vardır.
- Global dal çıkarıldığında AUC **0.9771**, accuracy **0.9190** oldu. No_global − full AUC farkı **+0.0015** olmakla birlikte eşdeğer full − no_global aralığı **[-0.0047, +0.0017]** sıfırı kesmektedir. Global dalın artı katkısı desteklenmemiştir; görev+descriptor yapısı daha sade v2 adayıdır.
- `no_global` bu ablasyon setindeki dış-test sonuçları görülerek belirlenen en iyi varyanttır. Bu nedenle bağımsız doğrulama olmadan doğrulanmış yeni ana model olarak sunulmamalıdır.

## Hata yoğunlaşması

CA-HiTAF full için 149 katılımcı on tekrarın hiçbirinde yanlış sınıflandırılmadı; 16 katılımcı tekrarların en az yarısında, 6 katılımcı ise bütün tekrarlarında yanlış sınıflandırıldı.

Altı sürekli hatanın dördü Alzheimer, ikisi kontrol sınıfındadır. Çoğunlukla yanlış sınıflandırılan 16 katılımcı iki sınıfa eşit dağılmıştır (8 Alzheimer, 8 kontrol); hata yoğunlaşması yalnız bir sınıfa indirgenememektedir.

Katılımcı-düzeyi hata tablosu `participant_error_profiles.csv` dosyasındadır. Bu desenler yeni model ayarlamak için kullanılmamış, yalnız betimleyici olarak raporlanmıştır.

## Bilimsel not

Ablasyonlar aynı outer splitleri ve aynı uzman üretim sürecini kullanır. Tekrarlar aynı katılımcılara dayandığından güven aralıkları bağımsız dış-kohort belirsizliği değildir.

Toplam çalışma süresi: 56.3 dakika.

Ablasyon ve hata analizi burada tamamlanmıştır; sonuç görülerek yeni varyant çalıştırılmamıştır.
