# HiTAF-AD Özgünlük Denetimi

## Sonuç

HiTAF-AD güçlü ve leakage-kontrollü bir performans adayıdır; ancak mevcut taramaya göre yalnız task-aware ensemble veya multi-level fusion kullanması algoritmik özgünlük için yeterli değildir.

## Kavramsal olarak örtüşen çalışmalar

| Çalışma | Yaklaşım | HiTAF-AD ile örtüşme | Belirgin fark |
|---|---|---|---|
| Saha ve ark., 2025, DOI `10.1007/s13369-025-10702-z` | Task-specific temsiller; LR, XGBoost, LightGBM, CatBoost stacking; RF meta-model | Görev farkındalığı ve stacked karar fusion | HiTAF 25 ayrı görev uzmanı, dört global kol, explicit disagreement/reliability özetleri ve tekrarlı nested OOF fusion kullanır |
| Yao ve ark., 2026, DOI `10.1016/j.inffus.2025.104112` | Tensor/Tucker yapısal fusion, transfer learning ve decision fusion | Çok seviyeli bilgi birleştirme | HiTAF tensor/transfer learning kullanmaz; olasılık uzmanlarını ve global tabular modelleri birleştirir |
| Rehman ve Mitra, 2025, DOI `10.3390/info16030249` | Hibrit stacking ve task-aware modelleme | Ensemble ve görev yapısının kullanımı | HiTAF'ın tam 25-task-expert + global-expert + reliability feature akışı farklı görünmektedir |
| Fatima ve ark., 2026, DOI `10.1371/journal.pone.0361117` | Global stacking, nested validation, task azaltma | OOF stacking ve güvenilir değerlendirme | Görevler ayrı olasılık uzmanları olarak global kol ile aynı fusion katmanında birleştirilmez |

## Savunulabilir mevcut katkı tanımı

HiTAF-AD'nin olası katkısı yeni bir stacking algoritması icat etmek değil; aşağıdaki bileşimi denetlenebilir biçimde değerlendirmektir:

1. Dört global 450-özellik modelinin olasılıkları.
2. Yirmi beş ayrı 18-özellik görev uzmanının olasılıkları.
3. Global ve görev kollarının disagreement, marj, oy oranı ve branch-gap özetleri.
4. Yalnız dış-eğitim OOF tahminlerinden öğrenilen düzenlileştirilmiş fusion.
5. Aynı katılımcı bölmelerinde 10×5 dış ve 3 iç katlı karşılaştırma.

## Yayın öncesi gerekli doğrulama

- Üç örtüşen çalışmanın tam metin yöntem akışları ve mümkünse kodları satır düzeyinde karşılaştırılmalıdır.
- “First”, “novel” veya “ilk kez” ifadeleri bu doğrulama tamamlanmadan kullanılmamalıdır.
- Dış veri bulunamazsa çalışma-düzeyi tekrar kullanım yanlılığı açıkça yazılmalıdır.
- HiTAF katkısı algoritmik yenilik yerine güvenilir dual-scale task/global fusion çerçevesi olarak konumlandırılabilir.
