# Full classifier: frozen official test, seed 2

Run: `full-s2-20261204-225024`. Model: `full-s2`.
Bootstrap: 1,000 item resamples (95% percentile intervals).
The checkpoint, calibration, label maps, manifest, feature cache and bootstrap count were hashed
before test inference. The resulting prediction and metric hashes are recorded in
`evaluation_complete.json`. No test-driven configuration changes were made.

| Official task | Rows | Macro-F1 [95% CI] | Weighted-F1 | Accuracy | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Informativeness | 1,534 | 0.925 [0.910, 0.938] | 0.935 | 0.936 | 0.018 | 0.103 |
| Humanitarian | 955 | 0.826 [0.761, 0.880] | 0.874 | 0.872 | 0.028 | 0.183 |
| Severity, gold gated | 529 | 0.559 [0.506, 0.614] | 0.673 | 0.673 | 0.034 | 0.447 |
| Severity, predicted gated | 529 | 0.539 [0.484, 0.592] | 0.662 | 0.658 | 0.034 | 0.447 |
| Severity, DMD | 1,138 | 0.439 [0.402, 0.471] | 0.313 | 0.264 | 0.035 | 0.227 |
| Disaster type, combined | 3,213 | 0.854 [0.841, 0.866] | 0.874 | 0.876 | 0.028 | 0.185 |
| Disaster type, AIDR-DT | 2,091 | 0.783 [0.767, 0.800] | 0.895 | 0.890 | 0.047 | 0.172 |
| Disaster type, DMD | 1,122 | 0.763 [0.722, 0.798] | 0.842 | 0.848 | 0.031 | 0.210 |

## Hierarchy and abstention

Hierarchy contradiction rate: **0.000**.
Humanitarian review coverage: **0.918**; selective macro-F1:
**0.901**; selective accuracy:
**0.906**; errors routed to review:
**0.328**; AURC: **0.030**.
Predicted-gated severity coverage: **0.975**.

## Per-class results and confusion matrices

### Informativeness

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| not_informative | 504 | 0.963 | 0.837 | 0.896 |
| informative | 1,030 | 0.925 | 0.984 | 0.954 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | not_informative | informative |
|---|---:|---:|
| not_informative | 422 | 82 |
| informative | 16 | 1014 |

### Humanitarian

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| affected_individuals | 9 | 0.545 | 0.667 | 0.600 |
| infrastructure_and_utility_damage | 81 | 0.929 | 0.963 | 0.945 |
| not_humanitarian | 504 | 0.973 | 0.802 | 0.879 |
| other_relevant_information | 235 | 0.792 | 0.953 | 0.865 |
| rescue_volunteering_or_donation_effort | 126 | 0.747 | 0.960 | 0.840 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | affected_individuals | infrastructure_and_utility_damage | not_humanitarian | other_relevant_information | rescue_volunteering_or_donation_effort |
|---|---:|---:|---:|---:|---:|
| affected_individuals | 6 | 0 | 0 | 1 | 2 |
| infrastructure_and_utility_damage | 1 | 78 | 1 | 0 | 1 |
| not_humanitarian | 3 | 6 | 404 | 55 | 36 |
| other_relevant_information | 1 | 0 | 8 | 224 | 2 |
| rescue_volunteering_or_donation_effort | 0 | 0 | 2 | 3 | 121 |

### Severity, gold gated

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| little_or_no_damage | 71 | 0.677 | 0.296 | 0.412 |
| mild_damage | 126 | 0.394 | 0.532 | 0.453 |
| severe_damage | 332 | 0.817 | 0.807 | 0.812 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | little_or_no_damage | mild_damage | severe_damage |
|---|---:|---:|---:|
| little_or_no_damage | 21 | 41 | 9 |
| mild_damage | 8 | 67 | 51 |
| severe_damage | 2 | 62 | 268 |

### Severity, predicted gated

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| little_or_no_damage | 71 | 0.739 | 0.239 | 0.362 |
| mild_damage | 126 | 0.393 | 0.524 | 0.449 |
| severe_damage | 332 | 0.815 | 0.798 | 0.807 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | little_or_no_damage | mild_damage | severe_damage | n/a |
|---|---:|---:|---:|---:|
| little_or_no_damage | 17 | 41 | 9 | 4 |
| mild_damage | 4 | 66 | 51 | 5 |
| severe_damage | 2 | 61 | 265 | 4 |
| n/a | 0 | 0 | 0 | 0 |

### Severity, DMD

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| little_or_no_damage | 778 | 0.745 | 0.098 | 0.173 |
| mild_damage | 132 | 0.403 | 0.409 | 0.406 |
| severe_damage | 228 | 0.733 | 0.746 | 0.739 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | little_or_no_damage | mild_damage | severe_damage | n/a |
|---|---:|---:|---:|---:|
| little_or_no_damage | 76 | 37 | 13 | 652 |
| mild_damage | 18 | 54 | 49 | 11 |
| severe_damage | 8 | 43 | 170 | 7 |
| n/a | 0 | 0 | 0 | 0 |

### Disaster type, combined

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| earthquake | 411 | 0.891 | 0.871 | 0.881 |
| fire | 285 | 0.939 | 0.965 | 0.952 |
| flood | 603 | 0.851 | 0.939 | 0.893 |
| hurricane | 352 | 0.831 | 0.741 | 0.784 |
| landslide | 268 | 0.945 | 0.836 | 0.887 |
| not_disaster | 990 | 0.928 | 0.947 | 0.938 |
| other_disaster | 304 | 0.660 | 0.632 | 0.645 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | earthquake | fire | flood | hurricane | landslide | not_disaster | other_disaster |
|---|---:|---:|---:|---:|---:|---:|---:|
| earthquake | 358 | 1 | 0 | 6 | 4 | 11 | 31 |
| fire | 1 | 275 | 0 | 2 | 0 | 0 | 7 |
| flood | 0 | 0 | 566 | 18 | 4 | 12 | 3 |
| hurricane | 5 | 3 | 41 | 261 | 2 | 6 | 34 |
| landslide | 11 | 2 | 12 | 4 | 224 | 3 | 12 |
| not_disaster | 7 | 1 | 24 | 7 | 1 | 938 | 12 |
| other_disaster | 20 | 11 | 22 | 16 | 2 | 41 | 192 |

### Disaster type, AIDR-DT

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| earthquake | 376 | 0.929 | 0.910 | 0.919 |
| fire | 214 | 0.963 | 0.967 | 0.965 |
| flood | 533 | 0.879 | 0.936 | 0.906 |
| hurricane | 279 | 0.856 | 0.806 | 0.830 |
| landslide | 257 | 0.947 | 0.833 | 0.886 |
| not_disaster | 415 | 0.916 | 0.899 | 0.908 |
| other_disaster | 17 | 0.045 | 0.118 | 0.066 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | earthquake | fire | flood | hurricane | landslide | not_disaster | other_disaster |
|---|---:|---:|---:|---:|---:|---:|---:|
| earthquake | 342 | 0 | 0 | 6 | 4 | 8 | 16 |
| fire | 1 | 207 | 0 | 2 | 0 | 0 | 4 |
| flood | 0 | 0 | 499 | 17 | 4 | 11 | 2 |
| hurricane | 5 | 3 | 35 | 225 | 2 | 5 | 4 |
| landslide | 11 | 2 | 12 | 4 | 214 | 3 | 11 |
| not_disaster | 7 | 1 | 21 | 7 | 1 | 373 | 5 |
| other_disaster | 2 | 2 | 1 | 2 | 1 | 7 | 2 |

### Disaster type, DMD

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| earthquake | 35 | 0.471 | 0.457 | 0.464 |
| fire | 71 | 0.872 | 0.958 | 0.913 |
| flood | 70 | 0.691 | 0.957 | 0.802 |
| hurricane | 73 | 0.706 | 0.493 | 0.581 |
| landslide | 11 | 0.909 | 0.909 | 0.909 |
| not_disaster | 575 | 0.935 | 0.983 | 0.958 |
| other_disaster | 287 | 0.769 | 0.662 | 0.712 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | earthquake | fire | flood | hurricane | landslide | not_disaster | other_disaster |
|---|---:|---:|---:|---:|---:|---:|---:|
| earthquake | 16 | 1 | 0 | 0 | 0 | 3 | 15 |
| fire | 0 | 68 | 0 | 0 | 0 | 0 | 3 |
| flood | 0 | 0 | 67 | 1 | 0 | 1 | 1 |
| hurricane | 0 | 0 | 6 | 36 | 0 | 1 | 30 |
| landslide | 0 | 0 | 0 | 0 | 10 | 0 | 1 |
| not_disaster | 0 | 0 | 3 | 0 | 0 | 565 | 7 |
| other_disaster | 18 | 9 | 21 | 14 | 1 | 34 | 190 |

## Scope

This is one trained seed on the fixed official selectors. It is an E1/E6 result,
but the planned three-seed summary, B1–B4/B6 baselines, ablations, LOEO and HumAID
runs are still outstanding. Development-set checkpoint selection and calibration
are recorded in this run's `metrics_dev.json`; B5 is reported separately in
`baselines_clip_zeroshot.md`. Do not use this report as a complete E1–E6 table.

## Figures

![Reliability diagrams for the four heads](../figures/classifier_seed2_reliability.png)

![Humanitarian risk–coverage curve](../figures/classifier_seed2_risk_coverage.png)

## Reproduce

```bash
maledis-model evaluate --run runs/classifier/full-s2-20261204-225024
maledis-model report --run runs/classifier/full-s2-20261204-225024
```
