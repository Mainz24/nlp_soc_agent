# T11 Baseline Results (TF-IDF + LR / LinearSVC)

## Variant A (n_unique_train=68,424, 11715.6s)
- logreg: pooled macro-F1=0.0723 (CI [0.0065, 0.1729], n_hosts=36) | attack-only=0.0565 | acc=0.0828 | bal-acc=0.0979
  per-fold macro-F1: 0=0.0049, 1=0.0425, 2=0.0822
- svc: pooled macro-F1=0.2361 (CI [0.1398, 0.3372], n_hosts=36) | attack-only=0.1627 | acc=0.3269 | bal-acc=0.2665
  per-fold macro-F1: 0=0.1225, 1=0.1790, 2=0.3408
## Variant B (n_unique_train=70,138, 12704.8s)
- logreg: pooled macro-F1=0.1352 (CI [0.0518, 0.1996], n_hosts=36) | attack-only=0.1020 | acc=0.2037 | bal-acc=0.1427
  per-fold macro-F1: 0=0.0901, 1=0.0173, 2=0.1450
- svc: pooled macro-F1=0.2366 (CI [0.1426, 0.3374], n_hosts=36) | attack-only=0.1634 | acc=0.3269 | bal-acc=0.2642
  per-fold macro-F1: 0=0.1228, 1=0.1757, 2=0.3399

OOF parquet: /kaggle/working/outputs/t11/t11_oof_predictions.parquet (1,065,424 rows)
Wall time: 24894.6s
