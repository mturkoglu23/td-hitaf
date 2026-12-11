# TD-HiTAF Özgünlük Denetimi

## Sonuç

TD-HiTAF için güvenli tanım **görev ve ölçüm eksenlerini olasılık uzmanları olarak birleştiren yeni integratif çift-eksenli çerçeve**dir. “İlk”, “tamamen yeni” veya klinik olarak doğrulanmış yöntem iddiası desteklenmemektedir.

## Literatürden farkı

- Task-specific stacking çalışmaları görev uzmanlarını birleştirir; TD-HiTAF ayrıca aynı descriptor'ı 25 görev boyunca modelleyen 18 çapraz-görev uzmanı kurar.
- Tucker/tensor fusion çalışması görev–özellik yapısını düşük-rank tensör ve transfer learning ile modeller; TD-HiTAF tensör ayrıştırması veya kaynak-domain transferi kullanmaz, iki eksendeki OOF olasılık uzmanlarını düzenlileştirilmiş fusion ile birleştirir.
- Global stacking ve calibration çalışmaları heterojen global sınıflandırıcıları birleştirir; TD-HiTAF'ın birimleri görev ve descriptor gruplarıdır.
- Stroke-level çalışmalar ham sinyaller kullanır; TD-HiTAF yalnız resmî UCI 450 özellik tablosunda yeniden üretilebilir.

## Savunulabilir katkı

1. 25 task ve 18 descriptor ekseninin simetrik uzmanlaştırılması.
2. Yalnız outer-training OOF olasılıklarıyla fusion.
3. 10×5 leakage-kontrollü değerlendirme, branch ablasyonu ve katılımcı-düzeyi düzeltilmiş istatistik.
4. Literatür headline sonuçlarının aynı kod tabanında protokol-duyarlılık replikasyonu.

Tek küçük kohort ve dış doğrulama eksikliği açık sınırlılıktır.

