# Yeniden Üretilebilirlik Paketi

## Ana girdiler

- Veri: `data/raw/darwin_original/DARWIN/DARWIN.csv`
- Final model tanımı: `FINAL_MODEL_LOCK.md`
- Final tahminler: `results/ca_hitaf_ablation/predictions.csv`, model=`no_global`

## Çalıştırma sırası

1. `python scripts/train_ca_hitaf_ablation.py`
2. `python scripts/final_evidence_analysis.py`
3. `python scripts/audit_td_hitaf_stability.py`
4. `python scripts/replicate_ieee_2024.py`
5. `python scripts/run_external_final_package.py --repeats 10 --trees 100 --resamples 10000 --output-dir results/external_final --report EXTERNAL_FINAL_RESULTS.md`

Ana deneyler Python 3.12.7, numpy 1.26.4, pandas 2.2.2, scipy 1.13.1, scikit-learn 1.5.1 ve xgboost 3.2.0 ile çalıştırılmıştır. Seed dizisi 42–51; final karar eşiği 0,5'tir. Katılımcı ID hiçbir modelde predictor değildir.

Raporlanan bütün ana metrikler held-out tahminlerden üretilir. Best-seed dosyası bilimsel ana performans değildir.

## Dış veri final paketi

- Kod: `scripts/run_external_final_package.py`
- Sonuç raporu: `EXTERNAL_FINAL_RESULTS.md`
- Tekrarlı tahminler: `results/external_final/predictions.csv`
- Fold kayıtları: `results/external_final/fold_metrics.csv`
- Özet: `results/external_final/summary.csv`
- Paired testler: `results/external_final/paired_comparisons.csv`
- Preti yaş eşleşmeleri: `results/external_final/preti_age_matches.csv`
- Inputlog LOOCV: `results/external_final/inputlog_loocv_predictions.csv` ve
  `inputlog_loocv_summary.csv`

Final dış koşu 10×5 outer, 3-fold inner, seed 42–51, 100 RF ağacı, sabit 0,5
eşik ve 10.000 paired bootstrap/permutation yeniden örneklemesi kullanır.

