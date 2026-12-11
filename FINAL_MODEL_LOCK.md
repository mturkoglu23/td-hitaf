# Final Model Kilidi

## Model

**TD-HiTAF-Fixed**: 25 görev Random Forest uzmanı + 18 descriptor-across-task Random Forest uzmanı + elastic-net lojistik OOF fusion + sabit 0,5 karar eşiği.

Global uzman dalı ablasyonda katkı göstermediği için çıkarılmıştır. Adaptif eşik balanced accuracy'yi düşürdüğü için kullanılmaz. Ana performans, `results/ca_hitaf_ablation/predictions.csv` içindeki `no_global` varyantıdır.

## Kilitli ana sonuç

- Accuracy: 0,91897
- Balanced accuracy: 0,91907
- ROC-AUC: 0,97709
- PR-AUC: 0,97880
- Brier: 0,06401

Yeni model/seed/eşik araması bu ana sonucu değiştirmeyecektir. Best-seed sonuçları yalnız iyimser literatür-karşılaştırma senaryosu olarak ayrı raporlanacaktır.

