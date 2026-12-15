**Primary comparisons on the test** (first minus second model, log loss, paired by answer, with a 95% learner-bootstrap interval; p: Holm-adjusted over the 12 comparisons)

| Comparison | New wording | p | All activities | p |
| --- | ---: | ---: | ---: | ---: |
| Logistic − Very basic baseline | −0.022 (−0.036, −0.006) | 0.048 | −0.046 (−0.065, −0.029) | < 0.01 |
| DKT, three seeds − Very basic baseline | −0.008 (−0.019, 0.003) | 0.475 | −0.013 (−0.023, −0.004) | 0.045 |
| Language model − Very basic baseline | −0.013 (−0.029, 0.003) | 0.475 | −0.035 (−0.053, −0.018) | < 0.01 |
| Logistic − DKT, three seeds | −0.014 (−0.025, −0.003) | 0.109 | −0.033 (−0.047, −0.020) | < 0.01 |
| Logistic − Language model | −0.009 (−0.021, 0.003) | 0.475 | −0.011 (−0.023, 0.001) | 0.333 |
| DKT, three seeds − Language model | 0.005 (−0.010, 0.019) | 0.538 | 0.022 (0.007, 0.037) | 0.048 |

**Scores on the test** (secondary)

| Model | Log loss, new wording | Log loss, all | AUC, new wording | Calibration error, new wording | Calibration error, all |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base rate | 0.691 | 0.694 | 0.500 | 0.011 | 0.022 |
| Very basic baseline | 0.660 | 0.649 | 0.612 | 0.070 | 0.045 |
| BKT | 0.649 | 0.633 | 0.655 | 0.038 | 0.017 |
| Rasch | 0.685 | 0.653 | 0.568 | 0.027 | 0.051 |
| AFM | 0.659 | 0.638 | 0.649 | 0.059 | 0.042 |
| PFA | 0.651 | 0.636 | 0.652 | 0.036 | 0.032 |
| Logistic | 0.639 | 0.603 | 0.680 | 0.033 | 0.032 |
| DKT, three seeds | 0.652 | 0.636 | 0.650 | 0.037 | 0.040 |
| Language model | 0.648 | 0.614 | 0.667 | 0.042 | 0.030 |
| Language model, second seed | 0.642 | 0.608 | 0.679 | 0.015 | 0.011 |
| Language model, two seeds | 0.641 | 0.607 | 0.680 | 0.026 | 0.025 |

**Each main model against the best literature baseline on development, AFM**

| Main model | New wording | All activities |
| --- | ---: | ---: |
| Logistic | −0.020 (−0.032, −0.009) | −0.035 (−0.048, −0.022) |
| DKT, three seeds | −0.006 (−0.014, 0.002) | −0.002 (−0.010, 0.006) |
| Language model | −0.011 (−0.026, 0.003) | −0.024 (−0.039, −0.009) |

**Difference from the very basic baseline on new wording, by the learner's number of earlier answers** (first row: the baseline's log loss)

| Model | 0-2 (299) | 3-9 (393) | 10-49 (434) | 50+ (14) |
| --- | ---: | ---: | ---: | ---: |
| Very basic baseline | 0.640 | 0.679 | 0.655 | 0.730 |
| Logistic | −0.008 (−0.032, 0.016) | −0.024 (−0.047, 0.000) | −0.029 (−0.052, 0.000) | −0.056 (−0.073, −0.047) |
| DKT, three seeds | 0.003 (−0.006, 0.011) | −0.018 (−0.034, −0.001) | −0.007 (−0.028, 0.017) | 0.002 (−0.032, 0.064) |
| Language model | 0.011 (−0.013, 0.036) | −0.011 (−0.039, 0.020) | −0.031 (−0.057, −0.005) | 0.005 (−0.017, 0.045) |

**Difference from the very basic baseline on new wording, by exercise kind** (first row: the baseline's log loss)

| Model | choose one answer (138) | several parts (583) | write the answer (419) |
| --- | ---: | ---: | ---: |
| Very basic baseline | 0.495 | 0.676 | 0.694 |
| Logistic | −0.004 (−0.038, 0.030) | −0.029 (−0.053, −0.005) | −0.017 (−0.039, 0.003) |
| DKT, three seeds | −0.007 (−0.024, 0.009) | −0.020 (−0.036, −0.004) | 0.009 (−0.011, 0.028) |
| Language model | 0.013 (−0.025, 0.051) | −0.013 (−0.036, 0.011) | −0.021 (−0.047, 0.007) |

**Seed of the language model** (first minus second, log loss; first seed: the main model)

| Difference | New wording | All activities |
| --- | ---: | ---: |
| Language model, second seed − Language model | −0.006 (−0.016, 0.005) | −0.006 (−0.015, 0.003) |
| Language model, two seeds − Language model | −0.007 (−0.012, −0.001) | −0.007 (−0.011, −0.002) |
| Logistic − Language model, second seed | −0.003 (−0.015, 0.008) | −0.005 (−0.018, 0.006) |
| Logistic − Language model, two seeds | −0.002 (−0.013, 0.008) | −0.004 (−0.016, 0.006) |

**By earlier answers, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Earlier answers | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, DKT, three seeds | Calibration, DKT, three seeds | Log loss, Language model | Calibration, Language model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0-2 | 143 | 374 | 0.49 | 0.619 | 0.000 (−0.043, 0.044) | 0.654 | 0.015 (−0.033, 0.064) | 0.638 | −0.035 (−0.082, 0.012) |
| 3-9 | 94 | 534 | 0.50 | 0.603 | 0.016 (−0.025, 0.056) | 0.629 | 0.025 (−0.018, 0.066) | 0.615 | −0.021 (−0.062, 0.020) |
| 10-49 | 57 | 549 | 0.50 | 0.590 | 0.008 (−0.030, 0.045) | 0.627 | 0.032 (−0.011, 0.076) | 0.593 | −0.033 (−0.071, 0.003) |
| 50+ | 2 | 14 | 0.57 | 0.674 | −0.040 (−0.044, −0.033) | 0.733 | −0.009 (−0.060, 0.082) | 0.735 | −0.132 (−0.139, −0.119) |

**By account class, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Account class | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, DKT, three seeds | Calibration, DKT, three seeds | Log loss, Language model | Calibration, Language model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| education account | 3 | 7 | 0.57 | 0.577 | −0.047 (−0.178, 0.571) | 0.544 | −0.061 (−0.175, 0.442) | 0.642 | −0.090 (−0.192, 0.515) |
| organisation account | 41 | 401 | 0.57 | 0.612 | −0.007 (−0.039, 0.037) | 0.635 | −0.020 (−0.061, 0.029) | 0.631 | −0.056 (−0.096, −0.010) |
| public | 69 | 620 | 0.51 | 0.639 | 0.014 (−0.024, 0.048) | 0.654 | 0.012 (−0.034, 0.052) | 0.646 | −0.027 (−0.067, 0.006) |
| research participant | 30 | 443 | 0.41 | 0.546 | 0.016 (−0.022, 0.055) | 0.611 | 0.084 (0.045, 0.124) | 0.552 | −0.009 (−0.042, 0.025) |

**By format, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Format | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, DKT, three seeds | Calibration, DKT, three seeds | Log loss, Language model | Calibration, Language model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| categorization | 99 | 311 | 0.32 | 0.541 | 0.030 (−0.019, 0.076) | 0.597 | 0.042 (−0.018, 0.097) | 0.543 | −0.007 (−0.056, 0.037) |
| fill in the blank | 84 | 185 | 0.52 | 0.680 | −0.064 (−0.120, −0.013) | 0.683 | −0.055 (−0.113, 0.003) | 0.701 | −0.106 (−0.164, −0.050) |
| matching | 91 | 217 | 0.64 | 0.583 | −0.031 (−0.097, 0.041) | 0.635 | 0.001 (−0.071, 0.077) | 0.608 | −0.070 (−0.138, 0.001) |
| multiple choice | 83 | 220 | 0.78 | 0.518 | −0.028 (−0.078, 0.024) | 0.529 | −0.053 (−0.102, 0.001) | 0.539 | −0.061 (−0.106, −0.013) |
| open answer | 116 | 450 | 0.42 | 0.656 | 0.071 (0.023, 0.114) | 0.692 | 0.099 (0.045, 0.150) | 0.656 | 0.020 (−0.027, 0.064) |
| sequencing | 51 | 88 | 0.47 | 0.652 | −0.043 (−0.137, 0.051) | 0.651 | 0.004 (−0.088, 0.102) | 0.667 | −0.035 (−0.132, 0.063) |

**By language, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Language | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, DKT, three seeds | Calibration, DKT, three seeds | Log loss, Language model | Calibration, Language model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| missing | 2 | 10 | 0.40 | 0.811 | 0.123 (0.058, 0.140) | 0.834 | 0.071 (0.014, 0.086) | 0.717 | 0.039 (0.020, 0.115) |
| en | 138 | 1,427 | 0.50 | 0.598 | 0.006 (−0.016, 0.027) | 0.633 | 0.022 (−0.004, 0.049) | 0.611 | −0.032 (−0.054, −0.009) |
| es | 4 | 34 | 0.44 | 0.733 | 0.104 (−0.096, 0.243) | 0.690 | 0.103 (−0.127, 0.225) | 0.701 | 0.023 (−0.168, 0.131) |

**By learner activity, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Learner activity | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, DKT, three seeds | Calibration, DKT, three seeds | Log loss, Language model | Calibration, Language model |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 21 | 21 | 0.43 | 0.657 | 0.050 (−0.141, 0.247) | 0.633 | 0.042 (−0.143, 0.238) | 0.669 | −0.001 (−0.195, 0.202) |
| 2-4 | 37 | 107 | 0.44 | 0.675 | 0.068 (0.001, 0.140) | 0.673 | 0.074 (0.005, 0.148) | 0.647 | 0.035 (−0.032, 0.107) |
| 5-10 | 28 | 210 | 0.54 | 0.653 | −0.002 (−0.065, 0.057) | 0.666 | −0.012 (−0.079, 0.052) | 0.680 | −0.045 (−0.115, 0.018) |
| 11+ | 57 | 1,133 | 0.50 | 0.586 | 0.004 (−0.022, 0.029) | 0.626 | 0.026 (−0.006, 0.058) | 0.597 | −0.034 (−0.059, −0.009) |
