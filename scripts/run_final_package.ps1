$ErrorActionPreference = 'Stop'
python scripts/final_evidence_analysis.py
python scripts/audit_td_hitaf_stability.py --repeats 10 --trees 100 --jobs -1 --out results/td_hitaf_stability
python scripts/replicate_ieee_2024.py --trees 200 --repeats 10 --out results/ieee_replication
