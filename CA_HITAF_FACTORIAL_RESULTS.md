# CA-HiTAF Ablasyon ve Hata Analizi Sonuçları

## Ablasyon performansı

| Varyant | ROC-AUC | Accuracy | Balanced accuracy | PR-AUC | Brier | ΔAUC (full'a göre) |
|---|---:|---:|---:|---:|---:|---:|
| ca_hitaf_full | 0.976 | 0.914 | 0.914 | 0.978 | 0.065 | +0.0000 |
| no_descriptor | 0.961 | 0.905 | 0.905 | 0.963 | 0.077 | -0.0146 |
| no_task | 0.967 | 0.903 | 0.903 | 0.968 | 0.076 | -0.0082 |
| no_global | 0.977 | 0.919 | 0.919 | 0.979 | 0.064 | +0.0015 |
| task_only | 0.967 | 0.906 | 0.906 | 0.969 | 0.076 | -0.0089 |
| descriptor_only | 0.968 | 0.908 | 0.908 | 0.968 | 0.075 | -0.0075 |

## Birincil descriptor katkısı

Full − no_descriptor tekrar-düzeyi ROC-AUC farkı: **+0.0146 ± 0.0084**, %95 t-aralığı **[+0.0086, +0.0205]**.

- Ortalama fark pozitif: **Evet**.
- Aralığın alt sınırı pozitif: **Evet**.

## Hata yoğunlaşması

CA-HiTAF full için 149 katılımcı on tekrarın hiçbirinde yanlış sınıflandırılmadı; 16 katılımcı tekrarların en az yarısında, 6 katılımcı ise bütün tekrarlarında yanlış sınıflandırıldı.

Katılımcı-düzeyi hata tablosu `participant_error_profiles.csv` dosyasındadır. Bu desenler yeni model ayarlamak için kullanılmamış, yalnız betimleyici olarak raporlanmıştır.

## Bilimsel not

Ablasyonlar aynı outer splitleri ve aynı uzman üretim sürecini kullanır. Tekrarlar aynı katılımcılara dayandığından güven aralıkları bağımsız dış-kohort belirsizliği değildir.

Toplam çalışma süresi: 47.2 dakika.

Ablasyon ve hata analizi burada tamamlanmıştır; sonuç görülerek yeni varyant çalıştırılmamıştır.
