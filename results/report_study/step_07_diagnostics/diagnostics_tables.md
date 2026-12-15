**Overfitting** (log loss; inner: the chosen settings on their inner splits; outer: the 5 outer folds; own fitting rows: the outer fits scored on the rows they were fitted on, mean of the folds)

| Model | Inner, new wording | Outer, new wording | Own fitting rows, all | Outer, all |
| --- | ---: | ---: | ---: | ---: |
| Logistic | 0.648 | 0.651 | 0.609 | 0.621 |
| DKT, three seeds | 0.656 | 0.656 | 0.635 | 0.639 |
| Language model | 0.652 | 0.645 | 0.586 | 0.617 |

**Learning curves** (log loss, mean of the folds and draws; DKT with its first seed only)

| Model | Share of fitting learners | Own fitting rows | Outer, new wording | Outer, all |
| --- | ---: | ---: | ---: | ---: |
| Logistic | 0.25 | 0.606 | 0.659 | 0.632 |
| Logistic | 0.5 | 0.607 | 0.654 | 0.625 |
| Logistic | 0.75 | 0.608 | 0.653 | 0.623 |
| Logistic | 1.0 | 0.609 | 0.652 | 0.621 |
| DKT, first seed | 0.25 | 0.635 | 0.666 | 0.653 |
| DKT, first seed | 0.5 | 0.636 | 0.661 | 0.645 |
| DKT, first seed | 0.75 | 0.635 | 0.659 | 0.642 |
| DKT, first seed | 1.0 | 0.640 | 0.663 | 0.643 |

**Use of the text** (variant minus model, log loss, paired by answer, 95% interval)

| Model | Variant | New wording | All activities |
| --- | --- | ---: | ---: |
| Logistic | without block T | −0.002 (−0.004, 0.000) | −0.001 (−0.003, 0.000) |
| Logistic | texts shuffled among exercises | 0.005 (0.000, 0.009) | 0.004 (0.000, 0.008) |
| DKT, three seeds | without exercise features | the chosen settings never read the text | |
| Language model | shuffled texts | 0.030 (0.022, 0.038) | 0.046 (0.038, 0.054) |
| Language model | zero shot | 0.537 (0.485, 0.589) | 0.605 (0.553, 0.659) |

**Seed of the language model** (log loss, paired by answer, 95% interval; first seed: the fits of steps 5 and 6; two seeds: the average of their logits)

| Difference | New wording | All activities |
| --- | ---: | ---: |
| second seed minus first | 0.007 (0.002, 0.012) | 0.005 (0.001, 0.010) |
| two seeds minus first | −0.001 (−0.003, 0.002) | −0.002 (−0.004, 0.000) |
| logistic minus second seed | −0.001 (−0.008, 0.005) | 0.001 (−0.005, 0.006) |
| logistic minus two seeds | 0.007 (0.001, 0.013) | 0.008 (0.002, 0.013) |

**Log loss on new wording by format**

| Format | Answers | Very basic baseline | Logistic | DKT, three seeds | Language model |
| --- | ---: | ---: | ---: | ---: | ---: |
| categorization | 827 | 0.705 | 0.665 | 0.674 | 0.662 |
| fill in the blank | 897 | 0.695 | 0.677 | 0.687 | 0.678 |
| matching | 767 | 0.636 | 0.625 | 0.617 | 0.600 |
| multiple choice | 632 | 0.561 | 0.556 | 0.554 | 0.560 |
| open answer | 1,989 | 0.695 | 0.669 | 0.679 | 0.666 |
| sequencing | 318 | 0.698 | 0.683 | 0.681 | 0.657 |

**Log loss on new wording by exercise kind**

| Exercise kind | Answers | Very basic baseline | Logistic | DKT, three seeds | Language model |
| --- | ---: | ---: | ---: | ---: | ---: |
| choose one answer | 650 | 0.566 | 0.558 | 0.558 | 0.563 |
| several parts | 2,791 | 0.682 | 0.660 | 0.663 | 0.649 |
| write the answer | 1,989 | 0.695 | 0.669 | 0.679 | 0.666 |

**Log loss on new wording by earlier answers**

| Earlier answers | Answers | Very basic baseline | Logistic | DKT, three seeds | Language model |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0-2 | 1,185 | 0.675 | 0.678 | 0.673 | 0.672 |
| 3-9 | 1,554 | 0.672 | 0.655 | 0.659 | 0.649 |
| 10-49 | 2,072 | 0.673 | 0.645 | 0.652 | 0.638 |
| 50+ | 619 | 0.666 | 0.612 | 0.633 | 0.610 |

**Distance from the format rate on new wording** (share of answers whose forecast differs from the format rate's by more than 0.1; 10th and 90th percentiles of the forecasts)

| Model | Share beyond | 10th percentile | 90th percentile |
| --- | ---: | ---: | ---: |
| Very basic baseline | 0.00 | 0.34 | 0.75 |
| Logistic | 0.42 | 0.35 | 0.75 |
| DKT, three seeds | 0.22 | 0.36 | 0.71 |
| Language model | 0.44 | 0.35 | 0.76 |

**By earlier answers, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Earlier answers | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, DKT, three seeds | Calibration, DKT, three seeds | Log loss, Language model | Calibration, Language model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0-2 | 571 | 1,478 | 0.49 | 0.658 | −0.003 (−0.028, 0.021) | 0.668 | 0.003 (−0.023, 0.029) | 0.648 | 0.003 (−0.022, 0.028) |
| 3-9 | 377 | 2,113 | 0.52 | 0.608 | 0.000 (−0.021, 0.021) | 0.625 | 0.001 (−0.021, 0.023) | 0.601 | 0.010 (−0.011, 0.031) |
| 10-49 | 226 | 2,515 | 0.52 | 0.615 | 0.002 (−0.022, 0.025) | 0.635 | 0.006 (−0.020, 0.031) | 0.612 | 0.006 (−0.018, 0.028) |
| 50+ | 19 | 619 | 0.59 | 0.612 | −0.010 (−0.065, 0.053) | 0.633 | −0.040 (−0.107, 0.024) | 0.610 | −0.016 (−0.069, 0.038) |

**By account class, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Account class | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, DKT, three seeds | Calibration, DKT, three seeds | Log loss, Language model | Calibration, Language model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| education account | 15 | 81 | 0.56 | 0.687 | 0.062 (−0.022, 0.200) | 0.674 | −0.005 (−0.064, 0.176) | 0.654 | 0.051 (−0.038, 0.176) |
| organisation account | 163 | 1,898 | 0.57 | 0.651 | −0.017 (−0.038, 0.006) | 0.654 | −0.040 (−0.065, −0.012) | 0.639 | −0.009 (−0.031, 0.015) |
| public | 262 | 2,939 | 0.53 | 0.651 | 0.004 (−0.019, 0.027) | 0.657 | −0.007 (−0.035, 0.018) | 0.648 | 0.011 (−0.014, 0.035) |
| research participant | 131 | 1,807 | 0.45 | 0.542 | 0.004 (−0.022, 0.027) | 0.591 | 0.052 (0.026, 0.078) | 0.540 | 0.006 (−0.018, 0.030) |

**By format, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Format | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, DKT, three seeds | Calibration, DKT, three seeds | Log loss, Language model | Calibration, Language model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| categorization | 357 | 1,254 | 0.34 | 0.573 | 0.023 (−0.005, 0.050) | 0.610 | 0.021 (−0.010, 0.053) | 0.568 | 0.000 (−0.026, 0.027) |
| fill in the blank | 355 | 1,014 | 0.46 | 0.659 | 0.000 (−0.032, 0.033) | 0.675 | 0.009 (−0.027, 0.046) | 0.665 | 0.019 (−0.014, 0.053) |
| matching | 381 | 1,005 | 0.65 | 0.605 | −0.029 (−0.058, −0.001) | 0.627 | −0.019 (−0.050, 0.013) | 0.576 | −0.025 (−0.053, 0.003) |
| multiple choice | 330 | 963 | 0.75 | 0.548 | −0.010 (−0.035, 0.017) | 0.552 | −0.033 (−0.061, −0.004) | 0.554 | −0.008 (−0.034, 0.020) |
| open answer | 453 | 2,113 | 0.50 | 0.666 | 0.000 (−0.022, 0.024) | 0.676 | 0.002 (−0.027, 0.032) | 0.662 | 0.010 (−0.015, 0.035) |
| sequencing | 214 | 376 | 0.45 | 0.676 | 0.011 (−0.039, 0.062) | 0.677 | 0.020 (−0.033, 0.076) | 0.658 | 0.063 (0.013, 0.115) |

**By language, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Language | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, DKT, three seeds | Calibration, DKT, three seeds | Log loss, Language model | Calibration, Language model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| missing | 15 | 110 | 0.53 | 0.765 | −0.068 (−0.200, 0.158) | 0.670 | −0.033 (−0.114, 0.103) | 0.635 | −0.010 (−0.080, 0.111) |
| de | 1 | 2 | 0.00 | 0.543 | 0.419 (0.419, 0.419) | 0.747 | 0.515 (0.515, 0.515) | 0.647 | 0.475 (0.475, 0.475) |
| en | 543 | 6,340 | 0.52 | 0.620 | 0.000 (−0.014, 0.014) | 0.638 | 0.000 (−0.016, 0.017) | 0.615 | 0.006 (−0.008, 0.020) |
| es | 21 | 273 | 0.56 | 0.618 | −0.007 (−0.080, 0.070) | 0.648 | −0.010 (−0.097, 0.083) | 0.632 | −0.017 (−0.100, 0.065) |

**By learner activity, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Learner activity | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, DKT, three seeds | Calibration, DKT, three seeds | Log loss, Language model | Calibration, Language model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 85 | 85 | 0.33 | 0.674 | 0.161 (0.065, 0.259) | 0.679 | 0.169 (0.074, 0.264) | 0.663 | 0.121 (0.021, 0.218) |
| 2-4 | 147 | 414 | 0.47 | 0.670 | 0.025 (−0.021, 0.071) | 0.669 | 0.020 (−0.026, 0.067) | 0.672 | 0.040 (−0.006, 0.086) |
| 5-10 | 113 | 829 | 0.54 | 0.675 | −0.014 (−0.044, 0.015) | 0.677 | −0.026 (−0.058, 0.005) | 0.656 | −0.003 (−0.033, 0.027) |
| 11+ | 226 | 5,397 | 0.53 | 0.610 | −0.004 (−0.020, 0.013) | 0.630 | −0.001 (−0.020, 0.018) | 0.605 | 0.001 (−0.015, 0.017) |

**Mitigations for Logistic** (protocol section 11; variant minus model on the 5 outer folds, above 0: the variant is worse; replaces: in how many outer folds the rule, with margin 0.002 and tolerance 0.001, takes the variant on the inner forecasts)

| Variant | New wording | All activities | Replaces |
| --- | ---: | ---: | ---: |
| recalibration by history group | 0.001 (−0.001, 0.002) | 0.000 (−0.001, 0.002) | 0 of 5 |
| recalibration by account class | 0.000 (−0.001, 0.002) | 0.000 (−0.001, 0.002) | 0 of 5 |
| indicators of 0 1 2 earlier answers | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) | 0 of 5 |
