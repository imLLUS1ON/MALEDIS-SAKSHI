# Full classifier: frozen official test, seed 1

Run: `full-s1-20261204-225025`. Model: `full-s1`.
Bootstrap: 1,000 item resamples (95% percentile intervals).
The checkpoint, calibration, label maps, manifest, feature cache and bootstrap count were hashed
before test inference. The resulting prediction and metric hashes are recorded in
`evaluation_complete.json`. No test-driven configuration changes were made.

| Official task | Rows | Macro-F1 [95% CI] | Weighted-F1 | Accuracy | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Informativeness | 1,534 | 0.920 [0.905, 0.934] | 0.930 | 0.930 | 0.011 | 0.110 |
| Humanitarian | 955 | 0.825 [0.768, 0.872] | 0.889 | 0.887 | 0.017 | 0.170 |
| Severity, gold gated | 529 | 0.531 [0.479, 0.584] | 0.652 | 0.654 | 0.098 | 0.454 |
| Severity, predicted gated | 529 | 0.500 [0.450, 0.557] | 0.637 | 0.635 | 0.098 | 0.454 |
| Severity, DMD | 1,138 | 0.431 [0.397, 0.461] | 0.289 | 0.250 | 0.058 | 0.256 |
| Disaster type, combined | 3,213 | 0.855 [0.841, 0.868] | 0.874 | 0.877 | 0.023 | 0.180 |
| Disaster type, AIDR-DT | 2,091 | 0.801 [0.777, 0.826] | 0.900 | 0.900 | 0.042 | 0.151 |
| Disaster type, DMD | 1,122 | 0.728 [0.683, 0.766] | 0.835 | 0.835 | 0.030 | 0.232 |

## Hierarchy and abstention

Hierarchy contradiction rate: **0.000**.
Humanitarian review coverage: **0.908**; selective macro-F1:
**0.882**; selective accuracy:
**0.920**; errors routed to review:
**0.361**; AURC: **0.028**.
Predicted-gated severity coverage: **0.974**.

## Per-class results and confusion matrices

### Informativeness

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| not_informative | 504 | 0.911 | 0.873 | 0.892 |
| informative | 1,030 | 0.939 | 0.958 | 0.949 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | not_informative | informative |
|---|---:|---:|
| not_informative | 440 | 64 |
| informative | 43 | 987 |

### Humanitarian

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| affected_individuals | 9 | 0.438 | 0.778 | 0.560 |
| infrastructure_and_utility_damage | 81 | 0.876 | 0.963 | 0.918 |
| not_humanitarian | 504 | 0.942 | 0.865 | 0.902 |
| other_relevant_information | 235 | 0.837 | 0.898 | 0.867 |
| rescue_volunteering_or_donation_effort | 126 | 0.852 | 0.913 | 0.881 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | affected_individuals | infrastructure_and_utility_damage | not_humanitarian | other_relevant_information | rescue_volunteering_or_donation_effort |
|---|---:|---:|---:|---:|---:|
| affected_individuals | 7 | 0 | 0 | 1 | 1 |
| infrastructure_and_utility_damage | 1 | 78 | 0 | 0 | 2 |
| not_humanitarian | 5 | 8 | 436 | 38 | 17 |
| other_relevant_information | 0 | 2 | 22 | 211 | 0 |
| rescue_volunteering_or_donation_effort | 3 | 1 | 5 | 2 | 115 |

### Severity, gold gated

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| little_or_no_damage | 71 | 0.633 | 0.268 | 0.376 |
| mild_damage | 126 | 0.367 | 0.484 | 0.418 |
| severe_damage | 332 | 0.799 | 0.801 | 0.800 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | little_or_no_damage | mild_damage | severe_damage |
|---|---:|---:|---:|
| little_or_no_damage | 19 | 42 | 10 |
| mild_damage | 8 | 61 | 57 |
| severe_damage | 3 | 63 | 266 |

### Severity, predicted gated

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| little_or_no_damage | 71 | 0.583 | 0.197 | 0.295 |
| mild_damage | 126 | 0.364 | 0.468 | 0.410 |
| severe_damage | 332 | 0.799 | 0.792 | 0.796 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | little_or_no_damage | mild_damage | severe_damage | n/a |
|---|---:|---:|---:|---:|
| little_or_no_damage | 14 | 41 | 10 | 6 |
| mild_damage | 7 | 59 | 56 | 4 |
| severe_damage | 3 | 62 | 263 | 4 |
| n/a | 0 | 0 | 0 | 0 |

### Severity, DMD

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| little_or_no_damage | 778 | 0.759 | 0.077 | 0.140 |
| mild_damage | 132 | 0.379 | 0.568 | 0.455 |
| severe_damage | 228 | 0.753 | 0.654 | 0.700 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | little_or_no_damage | mild_damage | severe_damage | n/a |
|---|---:|---:|---:|---:|
| little_or_no_damage | 60 | 61 | 12 | 645 |
| mild_damage | 10 | 75 | 37 | 10 |
| severe_damage | 9 | 62 | 149 | 8 |
| n/a | 0 | 0 | 0 | 0 |

### Disaster type, combined

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| earthquake | 411 | 0.821 | 0.949 | 0.880 |
| fire | 285 | 0.935 | 0.961 | 0.948 |
| flood | 603 | 0.886 | 0.892 | 0.889 |
| hurricane | 352 | 0.806 | 0.778 | 0.792 |
| landslide | 268 | 0.891 | 0.914 | 0.902 |
| not_disaster | 990 | 0.937 | 0.933 | 0.935 |
| other_disaster | 304 | 0.730 | 0.569 | 0.640 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | earthquake | fire | flood | hurricane | landslide | not_disaster | other_disaster |
|---|---:|---:|---:|---:|---:|---:|---:|
| earthquake | 390 | 0 | 0 | 7 | 1 | 5 | 8 |
| fire | 4 | 274 | 0 | 1 | 1 | 1 | 4 |
| flood | 1 | 0 | 538 | 34 | 7 | 19 | 4 |
| hurricane | 8 | 3 | 26 | 274 | 7 | 7 | 27 |
| landslide | 12 | 2 | 6 | 1 | 245 | 1 | 1 |
| not_disaster | 11 | 2 | 22 | 8 | 3 | 924 | 20 |
| other_disaster | 49 | 12 | 15 | 15 | 11 | 29 | 173 |

### Disaster type, AIDR-DT

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| earthquake | 376 | 0.903 | 0.968 | 0.935 |
| fire | 214 | 0.963 | 0.972 | 0.967 |
| flood | 533 | 0.906 | 0.889 | 0.898 |
| hurricane | 279 | 0.835 | 0.832 | 0.833 |
| landslide | 257 | 0.932 | 0.911 | 0.921 |
| not_disaster | 415 | 0.920 | 0.882 | 0.900 |
| other_disaster | 17 | 0.136 | 0.176 | 0.154 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | earthquake | fire | flood | hurricane | landslide | not_disaster | other_disaster |
|---|---:|---:|---:|---:|---:|---:|---:|
| earthquake | 364 | 0 | 0 | 5 | 1 | 4 | 2 |
| fire | 3 | 208 | 0 | 1 | 1 | 0 | 1 |
| flood | 1 | 0 | 474 | 30 | 7 | 18 | 3 |
| hurricane | 7 | 3 | 23 | 232 | 5 | 5 | 4 |
| landslide | 12 | 2 | 6 | 1 | 234 | 1 | 1 |
| not_disaster | 11 | 1 | 19 | 8 | 2 | 366 | 8 |
| other_disaster | 5 | 2 | 1 | 1 | 1 | 4 | 3 |

### Disaster type, DMD

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| earthquake | 35 | 0.361 | 0.743 | 0.486 |
| fire | 71 | 0.857 | 0.930 | 0.892 |
| flood | 70 | 0.762 | 0.914 | 0.831 |
| hurricane | 73 | 0.677 | 0.575 | 0.622 |
| landslide | 11 | 0.458 | 1.000 | 0.629 |
| not_disaster | 575 | 0.949 | 0.970 | 0.960 |
| other_disaster | 287 | 0.791 | 0.592 | 0.677 |

Confusion matrix (gold rows, predicted columns):

| Gold / predicted | earthquake | fire | flood | hurricane | landslide | not_disaster | other_disaster |
|---|---:|---:|---:|---:|---:|---:|---:|
| earthquake | 26 | 0 | 0 | 2 | 0 | 1 | 6 |
| fire | 1 | 66 | 0 | 0 | 0 | 1 | 3 |
| flood | 0 | 0 | 64 | 4 | 0 | 1 | 1 |
| hurricane | 1 | 0 | 3 | 42 | 2 | 2 | 23 |
| landslide | 0 | 0 | 0 | 0 | 11 | 0 | 0 |
| not_disaster | 0 | 1 | 3 | 0 | 1 | 558 | 12 |
| other_disaster | 44 | 10 | 14 | 14 | 10 | 25 | 170 |

## Scope

This is one trained seed on the fixed official selectors. It is an E1/E6 result,
but the planned three-seed summary, B1–B4/B6 baselines, ablations, LOEO and HumAID
runs are still outstanding. Development-set checkpoint selection and calibration
are recorded in this run's `metrics_dev.json`; B5 is reported separately in
`baselines_clip_zeroshot.md`. Do not use this report as a complete E1–E6 table.

## Figures

![Reliability diagrams for the four heads](../figures/classifier_seed1_reliability.png)

![Humanitarian risk–coverage curve](../figures/classifier_seed1_risk_coverage.png)

## Reproduce

```bash
maledis-model evaluate --run runs/classifier/full-s1-20261204-225025
maledis-model report --run runs/classifier/full-s1-20261204-225025
```
