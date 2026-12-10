# Full classifier: frozen official test, seed 0

Run: `full-s0-20261204-223226`. Model: `full-s0`.
Bootstrap: 1,000 item resamples (95% percentile intervals).
The checkpoint, calibration, label maps, manifest, feature cache and bootstrap count were hashed
before test inference. The resulting prediction and metric hashes are recorded in
`evaluation_complete.json`. No test-driven configuration changes were made.

| Official task | Rows | Macro-F1 [95% CI] | Weighted-F1 | Accuracy | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Informativeness | 1,534 | 0.910 [0.895, 0.924] | 0.919 | 0.919 | 0.016 | 0.122 |
| Humanitarian | 955 | 0.819 [0.748, 0.872] | 0.900 | 0.899 | 0.033 | 0.155 |
| Severity, gold gated | 529 | 0.547 [0.495, 0.600] | 0.654 | 0.664 | 0.061 | 0.438 |
| Severity, predicted gated | 529 | 0.521 [0.464, 0.575] | 0.637 | 0.637 | 0.061 | 0.438 |
| Severity, DMD | 1,138 | 0.427 [0.392, 0.456] | 0.286 | 0.251 | 0.035 | 0.237 |
| Disaster type, combined | 3,213 | 0.854 [0.840, 0.867] | 0.873 | 0.875 | 0.025 | 0.191 |
| Disaster type, AIDR-DT | 2,091 | 0.782 [0.766, 0.800] | 0.892 | 0.887 | 0.040 | 0.176 |
| Disaster type, DMD | 1,122 | 0.749 [0.696, 0.788] | 0.847 | 0.851 | 0.035 | 0.219 |

## Hierarchy and abstention

Hierarchy contradiction rate: **0.000**.
Humanitarian review coverage: **0.932**; selective macro-F1:
**0.899**; selective accuracy:
**0.926**; errors routed to review:
**0.312**; AURC: **0.027**.
Predicted-gated severity coverage: **0.958**.

## Per-class results and confusion matrices

### Informativeness

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| not_informative | 504 | 0.846 | 0.919 | 0.881 |
| informative | 1,030 | 0.958 | 0.918 | 0.938 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | not_informative | informative |
|---|---:|---:|
| not_informative | 463 | 41 |
| informative | 84 | 946 |

### Humanitarian

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| affected_individuals | 9 | 0.455 | 0.556 | 0.500 |
| infrastructure_and_utility_damage | 81 | 0.947 | 0.889 | 0.917 |
| not_humanitarian | 504 | 0.914 | 0.927 | 0.920 |
| other_relevant_information | 235 | 0.893 | 0.851 | 0.871 |
| rescue_volunteering_or_donation_effort | 126 | 0.865 | 0.913 | 0.888 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | affected_individuals | infrastructure_and_utility_damage | not_humanitarian | other_relevant_information | rescue_volunteering_or_donation_effort |
|---|---:|---:|---:|---:|---:|
| affected_individuals | 5 | 1 | 1 | 1 | 1 |
| infrastructure_and_utility_damage | 2 | 72 | 2 | 3 | 2 |
| not_humanitarian | 1 | 3 | 467 | 18 | 15 |
| other_relevant_information | 0 | 0 | 35 | 200 | 0 |
| rescue_volunteering_or_donation_effort | 3 | 0 | 6 | 2 | 115 |

### Severity, gold gated

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| little_or_no_damage | 71 | 0.714 | 0.352 | 0.472 |
| mild_damage | 126 | 0.364 | 0.373 | 0.369 |
| severe_damage | 332 | 0.764 | 0.840 | 0.801 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | little_or_no_damage | mild_damage | severe_damage |
|---|---:|---:|---:|
| little_or_no_damage | 25 | 31 | 15 |
| mild_damage | 8 | 47 | 71 |
| severe_damage | 2 | 51 | 279 |

### Severity, predicted gated

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| little_or_no_damage | 71 | 0.741 | 0.282 | 0.408 |
| mild_damage | 126 | 0.371 | 0.365 | 0.368 |
| severe_damage | 332 | 0.761 | 0.816 | 0.788 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | little_or_no_damage | mild_damage | severe_damage | n/a |
|---|---:|---:|---:|---:|
| little_or_no_damage | 20 | 30 | 15 | 6 |
| mild_damage | 6 | 46 | 70 | 4 |
| severe_damage | 1 | 48 | 271 | 12 |
| n/a | 0 | 0 | 0 | 0 |

### Severity, DMD

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| little_or_no_damage | 778 | 0.767 | 0.072 | 0.132 |
| mild_damage | 132 | 0.373 | 0.432 | 0.400 |
| severe_damage | 228 | 0.739 | 0.759 | 0.749 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | little_or_no_damage | mild_damage | severe_damage | n/a |
|---|---:|---:|---:|---:|
| little_or_no_damage | 56 | 58 | 13 | 651 |
| mild_damage | 12 | 57 | 48 | 15 |
| severe_damage | 5 | 38 | 173 | 12 |
| n/a | 0 | 0 | 0 | 0 |

### Disaster type, combined

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| earthquake | 411 | 0.879 | 0.866 | 0.873 |
| fire | 285 | 0.926 | 0.968 | 0.947 |
| flood | 603 | 0.937 | 0.859 | 0.896 |
| hurricane | 352 | 0.813 | 0.756 | 0.784 |
| landslide | 268 | 0.880 | 0.903 | 0.891 |
| not_disaster | 990 | 0.902 | 0.966 | 0.933 |
| other_disaster | 304 | 0.664 | 0.645 | 0.654 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | earthquake | fire | flood | hurricane | landslide | not_disaster | other_disaster |
|---|---:|---:|---:|---:|---:|---:|---:|
| earthquake | 356 | 2 | 0 | 8 | 4 | 8 | 33 |
| fire | 2 | 276 | 0 | 1 | 1 | 2 | 3 |
| flood | 2 | 0 | 518 | 29 | 15 | 34 | 5 |
| hurricane | 5 | 4 | 25 | 266 | 7 | 9 | 36 |
| landslide | 7 | 2 | 0 | 1 | 242 | 9 | 7 |
| not_disaster | 7 | 1 | 4 | 6 | 1 | 956 | 15 |
| other_disaster | 26 | 13 | 6 | 16 | 5 | 42 | 196 |

### Disaster type, AIDR-DT

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| earthquake | 376 | 0.931 | 0.899 | 0.915 |
| fire | 214 | 0.950 | 0.981 | 0.966 |
| flood | 533 | 0.940 | 0.857 | 0.897 |
| hurricane | 279 | 0.847 | 0.814 | 0.830 |
| landslide | 257 | 0.893 | 0.907 | 0.900 |
| not_disaster | 415 | 0.868 | 0.935 | 0.900 |
| other_disaster | 17 | 0.044 | 0.118 | 0.065 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | earthquake | fire | flood | hurricane | landslide | not_disaster | other_disaster |
|---|---:|---:|---:|---:|---:|---:|---:|
| earthquake | 338 | 1 | 0 | 7 | 4 | 6 | 20 |
| fire | 2 | 210 | 0 | 1 | 1 | 0 | 0 |
| flood | 2 | 0 | 457 | 23 | 15 | 33 | 3 |
| hurricane | 4 | 4 | 24 | 227 | 6 | 8 | 6 |
| landslide | 7 | 2 | 0 | 1 | 233 | 8 | 6 |
| not_disaster | 7 | 1 | 4 | 6 | 1 | 388 | 8 |
| other_disaster | 3 | 3 | 1 | 3 | 1 | 4 | 2 |

### Disaster type, DMD

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| earthquake | 35 | 0.429 | 0.514 | 0.468 |
| fire | 71 | 0.857 | 0.930 | 0.892 |
| flood | 70 | 0.910 | 0.871 | 0.891 |
| hurricane | 73 | 0.661 | 0.534 | 0.591 |
| landslide | 11 | 0.643 | 0.818 | 0.720 |
| not_disaster | 575 | 0.927 | 0.988 | 0.956 |
| other_disaster | 287 | 0.776 | 0.676 | 0.723 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | earthquake | fire | flood | hurricane | landslide | not_disaster | other_disaster |
|---|---:|---:|---:|---:|---:|---:|---:|
| earthquake | 18 | 1 | 0 | 1 | 0 | 2 | 13 |
| fire | 0 | 66 | 0 | 0 | 0 | 2 | 3 |
| flood | 0 | 0 | 61 | 6 | 0 | 1 | 2 |
| hurricane | 1 | 0 | 1 | 39 | 1 | 1 | 30 |
| landslide | 0 | 0 | 0 | 0 | 9 | 1 | 1 |
| not_disaster | 0 | 0 | 0 | 0 | 0 | 568 | 7 |
| other_disaster | 23 | 10 | 5 | 13 | 4 | 38 | 194 |

## Scope

This is one trained seed on the fixed official selectors. It is an E1/E6 result,
but the planned three-seed summary, B1–B4/B6 baselines, ablations, LOEO and HumAID
runs are still outstanding. Development-set checkpoint selection and calibration
are recorded in this run's `metrics_dev.json`; B5 is reported separately in
`baselines_clip_zeroshot.md`. Do not use this report as a complete E1–E6 table.

## Figures

![Reliability diagrams for the four heads](../figures/classifier_seed0_reliability.png)

![Humanitarian risk–coverage curve](../figures/classifier_seed0_risk_coverage.png)

## Reproduce

```bash
maledis-model evaluate --run runs/classifier/full-s0-20261204-223226
maledis-model report --run runs/classifier/full-s0-20261204-223226
```
