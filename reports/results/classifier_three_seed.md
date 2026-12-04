# Full classifier: three frozen standard seeds

All three runs used the same fixed standard train/dev/test split and the published-compatible official selectors. Each seed was trained on a private Kaggle NVIDIA Tesla T4 GPU (`configs/classifier/full.yaml`, fp16, effective batch 32), chosen independently of test results, calibrated on development data, then evaluated once on Kaggle with frozen input and output hashes and 1,000 bootstrap replicates before checksum-verified local restore.

| Official macro-F1 | Rows | Seed 0 | Seed 1 | Seed 2 | Mean ± sample SD |
|---|---:|---:|---:|---:|---:|
| Informativeness | 1,534 | 0.910 | 0.920 | 0.925 | 0.918 ± 0.008 |
| Humanitarian | 955 | 0.819 | 0.825 | 0.826 | 0.824 ± 0.004 |
| Severity, gold gated | 529 | 0.547 | 0.531 | 0.559 | 0.546 ± 0.014 |
| Severity, predicted gated | 529 | 0.521 | 0.500 | 0.539 | 0.520 ± 0.020 |
| Severity, DMD | 1,138 | 0.427 | 0.431 | 0.439 | 0.432 ± 0.006 |
| Disaster type, combined | 3,213 | 0.854 | 0.855 | 0.854 | 0.854 ± 0.001 |

All three hierarchical contradiction rates were zero. Humanitarian retained coverage was 0.932, 0.908 and 0.918 for seeds 0–2. Per-seed reports include 1,000-item percentile confidence intervals, per-class scores, confusion matrices, calibration and abstention results: [seed 0](classifier.md), [seed 1](classifier_seed1.md), [seed 2](classifier_seed2.md). Seed-to-seed SD measures variation across these three fits; it is not a confidence interval for generalization to new disasters. The held-out-event LOEO study addresses that separate question.

The weakest recurring head is DMD severity (mean macro-F1 0.432), and severity on the 529 gold-gated CrisisMMD images (0.546 ± 0.014) remains substantially harder than informativeness or disaster type. These limits should remain visible in the dashboard and discussion.

## Frozen runs

- `runs/classifier/full-s0-20261204-223226/` (best epoch 4/7, 13.0 min, peak 2.84 GiB)
- `runs/classifier/full-s1-20261204-225025/` (best epoch 7/10, 18.7 min, peak 2.84 GiB)
- `runs/classifier/full-s2-20261204-225024/` (best epoch 3/6, 11.2 min, peak 2.84 GiB)

Each directory contains `evaluation_request.json`, `evaluation_complete.json`, `predictions_official.parquet` and `metrics_test.json`. The request records hashes of the checkpoint, calibration, manifest, feature cache and bootstrap count; the completion marker hashes the predictions and metrics.
