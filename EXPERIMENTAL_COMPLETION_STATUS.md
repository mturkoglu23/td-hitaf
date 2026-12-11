# Deneysel Çalışmaların Tamamlanma Durumu

**Tarih:** 13 Kasım 2026

## Karar

Önceden onaylanan ana model, baseline, ablasyon, istatistik, protokol
duyarlılığı ve dış veri deneyleri tamamlanmıştır. Yeni model/seed/eşik araması
önerilmemektedir. Bundan sonraki ana çalışma makale tabloları, şekilleri,
Methods, Results, Discussion ve Limitations bölümlerinin hazırlanmasıdır.

## Tamamlanan deney blokları

| Blok | Durum | Ana çıktı |
|---|---|---|
| DARWIN veri denetimi | Tamamlandı | `DATASET_AUDIT.md` |
| Güncel literatür ve protokol denetimi | Tamamlandı | `LITERATURE_REVIEW.md` |
| LR/SVM/RF/XGBoost baseline | Tamamlandı | `BASELINE_RESULTS.md` |
| Özgün model geliştirme | Tamamlandı | `TD_HITAF_RESULTS.md` |
| Dal ablasyonları ve sabit eşik | Tamamlandı | `CA_HITAF_ABLATION_RESULTS.md` |
| Final paired istatistikler | Tamamlandı | `FINAL_STATISTICAL_RESULTS.md` |
| Uzman kararlılığı/açıklanabilirlik | Tamamlandı | `FINAL_STABILITY_RESULTS.md` |
| IEEE Access replikasyonu | Tamamlandı | `IEEE_REPLICATION_RESULTS.md` |
| Best-seed ve split duyarlılığı | Tamamlandı | `BEST_SEED_ANALYSIS.md` |
| Preti ve Inputlog kilitli mimari uygulaması | Tamamlandı | `EXTERNAL_TD_HITAF_RESULTS.md` |
| Dış baseline ve paired testler | Tamamlandı | `EXTERNAL_FINAL_RESULTS.md` |
| Preti age-only ve yaş eşleştirme | Tamamlandı | `EXTERNAL_FINAL_RESULTS.md` |
| Dış task/descriptor ablasyonu | Tamamlandı | `EXTERNAL_FINAL_RESULTS.md` |
| Inputlog nested LOOCV | Tamamlandı | `EXTERNAL_FINAL_RESULTS.md` |

## Final bilimsel sonuç

TD-HiTAF DARWIN'de 0,919 accuracy ve 0,977 AUC ile güçlü, leakage-kontrollü
bir sonuç üretmiştir. Buna karşın dış veri yeniden uygulamalarında basit
lojistik regresyon veya tek-dallı varyantlar rekabetçi ya da daha güçlüdür.
Özellikle Inputlog'da lojistik regresyon TD-HiTAF'tan anlamlı biçimde daha
yüksek AUC üretmiştir. Preti tam kohortta age-only AUC 0,972 olduğundan tam
kohort sonucu ciddi yaş/kohort karışması içerir.

Bu bulgular başarısız deney olarak saklanmalı ve gizlenmemelidir. Makalenin
özgün değeri yalnız yüksek performans değil; protokol disiplinini, dış veri
karıştırıcılarını ve karmaşık modelin hangi koşullarda basit modellere üstün
olmadığını birlikte göstermesidir.

## Deney sonrası kalan işler

- Nihai makale tezini ve hedef dergi kapsamını netleştirmek.
- Methods ve Results tablolarını sonuç dosyalarından üretmek.
- ROC/PR, kalibrasyon, confusion matrix ve mimari şekillerini hazırlamak.
- Discussion'da doğrudan/koşullu karşılaştırmaları ve negatif dış bulguları
  yorumlamak.
- Limitations, data/code availability ve etik/klinik iddia sınırlarını yazmak.

Bunlar yeni model geliştirme deneyleri değil, raporlama ve makale hazırlığı
işleridir.
