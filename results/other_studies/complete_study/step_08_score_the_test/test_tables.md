**Primary comparisons on the test: the final model, Logistic, against the comparison models** (log loss of the final model minus that of the other, paired by answer, with a 95% learner-bootstrap interval; p: Holm-adjusted over the 6 comparisons)

| Compared with | New wording | p | All activities | p |
| --- | ---: | ---: | ---: | ---: |
| Base rate | −0.053 (−0.068, −0.036) | < 0.01 | −0.091 (−0.115, −0.068) | < 0.01 |
| Very basic baseline | −0.022 (−0.036, −0.006) | 0.018 | −0.046 (−0.065, −0.029) | < 0.01 |
| MLP | 0.001 (−0.002, 0.004) | 0.964 | 0.000 (−0.003, 0.002) | 0.964 |

**Scores on the test** (secondary)

| Model | Log loss, new wording | Log loss, all | AUC, new wording | RMSE, new wording | Accuracy, new wording | Calibration error, new wording | Per-learner log loss, new wording |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base rate | 0.691 | 0.694 | 0.500 | 0.499 | 0.532 | 0.011 | 0.694 |
| Very basic baseline | 0.660 | 0.649 | 0.612 | 0.484 | 0.546 | 0.070 | 0.655 |
| BKT | 0.649 | 0.633 | 0.655 | 0.479 | 0.609 | 0.038 | 0.646 |
| Rasch | 0.685 | 0.653 | 0.568 | 0.496 | 0.562 | 0.027 | 0.691 |
| AFM | 0.659 | 0.638 | 0.649 | 0.483 | 0.609 | 0.059 | 0.660 |
| PFA | 0.651 | 0.636 | 0.652 | 0.479 | 0.613 | 0.036 | 0.649 |
| Logistic | 0.639 | 0.603 | 0.680 | 0.474 | 0.643 | 0.033 | 0.650 |
| Matrix factorization | 0.689 | 0.650 | 0.578 | 0.498 | 0.553 | 0.048 | 0.697 |
| Hierarchical | 0.652 | 0.614 | 0.656 | 0.480 | 0.607 | 0.026 | 0.663 |
| Boosted trees | 0.638 | 0.602 | 0.681 | 0.473 | 0.625 | 0.040 | 0.650 |
| MLP | 0.637 | 0.603 | 0.685 | 0.473 | 0.640 | 0.036 | 0.651 |
| DKT | 0.650 | 0.635 | 0.654 | 0.479 | 0.614 | 0.034 | 0.652 |
| SAKT | 0.661 | 0.637 | 0.636 | 0.484 | 0.597 | 0.052 | 0.655 |
| simpleKT | 0.661 | 0.639 | 0.633 | 0.485 | 0.576 | 0.054 | 0.658 |
| AKT | 0.660 | 0.624 | 0.653 | 0.484 | 0.604 | 0.064 | 0.661 |
| EERNN | 0.648 | 0.617 | 0.662 | 0.478 | 0.602 | 0.036 | 0.653 |
| EKT | 0.649 | 0.619 | 0.654 | 0.479 | 0.612 | 0.042 | 0.651 |
| SmolLM2-360M | 0.678 | 0.652 | 0.612 | 0.492 | 0.587 | 0.033 | 0.698 |
| Qwen2.5-0.5B | 0.650 | 0.614 | 0.672 | 0.479 | 0.618 | 0.058 | 0.655 |
| Llama 3.2 1B | 0.661 | 0.623 | 0.651 | 0.484 | 0.608 | 0.058 | 0.663 |
| Average of two | 0.638 | 0.603 | 0.683 | 0.473 | 0.639 | 0.032 | 0.650 |

**Every other family against the final model, Logistic** (secondary, without correction; the family minus the final model)

| Family | New wording | All activities |
| --- | ---: | ---: |
| Very basic baseline | 0.022 (0.006, 0.036) | 0.046 (0.029, 0.065) |
| BKT | 0.011 (−0.003, 0.023) | 0.030 (0.015, 0.048) |
| Rasch | 0.047 (0.031, 0.061) | 0.050 (0.033, 0.067) |
| AFM | 0.020 (0.009, 0.032) | 0.035 (0.022, 0.048) |
| PFA | 0.012 (−0.002, 0.025) | 0.033 (0.017, 0.050) |
| Matrix factorization | 0.050 (0.034, 0.065) | 0.047 (0.033, 0.061) |
| Hierarchical | 0.014 (0.003, 0.024) | 0.011 (−0.001, 0.023) |
| Boosted trees | −0.001 (−0.006, 0.005) | −0.001 (−0.007, 0.007) |
| MLP | −0.001 (−0.004, 0.002) | 0.000 (−0.002, 0.003) |
| DKT | 0.011 (0.000, 0.023) | 0.032 (0.018, 0.047) |
| SAKT | 0.022 (0.006, 0.037) | 0.034 (0.019, 0.052) |
| simpleKT | 0.022 (0.008, 0.036) | 0.035 (0.020, 0.051) |
| AKT | 0.022 (0.006, 0.038) | 0.021 (0.008, 0.034) |
| EERNN | 0.009 (−0.002, 0.021) | 0.014 (0.002, 0.027) |
| EKT | 0.011 (−0.002, 0.024) | 0.016 (0.002, 0.034) |
| SmolLM2-360M | 0.040 (0.026, 0.055) | 0.049 (0.030, 0.071) |
| Qwen2.5-0.5B | 0.012 (−0.003, 0.026) | 0.011 (−0.004, 0.026) |
| Llama 3.2 1B | 0.023 (0.008, 0.037) | 0.020 (0.004, 0.043) |
| Average of two | −0.001 (−0.002, 0.001) | 0.000 (−0.001, 0.001) |

**By earlier answers, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Earlier answers | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, Very basic baseline | Calibration, Very basic baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0-2 | 143 | 374 | 0.49 | 0.619 | 0.000 (−0.043, 0.044) | 0.654 | 0.027 (−0.023, 0.078) |
| 3-9 | 94 | 534 | 0.50 | 0.603 | 0.016 (−0.025, 0.056) | 0.654 | 0.019 (−0.035, 0.072) |
| 10-49 | 57 | 549 | 0.50 | 0.590 | 0.008 (−0.030, 0.045) | 0.638 | 0.018 (−0.043, 0.078) |
| 50+ | 2 | 14 | 0.57 | 0.674 | −0.040 (−0.044, −0.033) | 0.730 | −0.078 (−0.171, 0.090) |

**By account class, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Account class | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, Very basic baseline | Calibration, Very basic baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| education account | 3 | 7 | 0.57 | 0.577 | −0.047 (−0.178, 0.571) | 0.533 | −0.049 (−0.171, 0.452) |
| organisation account | 41 | 401 | 0.57 | 0.612 | −0.007 (−0.039, 0.037) | 0.650 | −0.056 (−0.111, 0.017) |
| public | 69 | 620 | 0.51 | 0.639 | 0.014 (−0.024, 0.048) | 0.662 | −0.007 (−0.068, 0.048) |
| research participant | 30 | 443 | 0.41 | 0.546 | 0.016 (−0.022, 0.055) | 0.631 | 0.127 (0.078, 0.177) |

**By format, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Format | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, Very basic baseline | Calibration, Very basic baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| categorization | 99 | 311 | 0.32 | 0.541 | 0.030 (−0.019, 0.076) | 0.624 | 0.025 (−0.049, 0.092) |
| fill in the blank | 84 | 185 | 0.52 | 0.680 | −0.064 (−0.120, −0.013) | 0.700 | −0.062 (−0.126, 0.006) |
| matching | 91 | 217 | 0.64 | 0.583 | −0.031 (−0.097, 0.041) | 0.653 | 0.006 (−0.068, 0.089) |
| multiple choice | 83 | 220 | 0.78 | 0.518 | −0.028 (−0.078, 0.024) | 0.527 | −0.027 (−0.079, 0.031) |
| open answer | 116 | 450 | 0.42 | 0.656 | 0.071 (0.023, 0.114) | 0.694 | 0.086 (0.028, 0.141) |
| sequencing | 51 | 88 | 0.47 | 0.652 | −0.043 (−0.137, 0.051) | 0.691 | −0.014 (−0.112, 0.095) |

**By language, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Language | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, Very basic baseline | Calibration, Very basic baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| missing | 2 | 10 | 0.40 | 0.811 | 0.123 (0.058, 0.140) | 0.795 | 0.091 (−0.007, 0.116) |
| en | 138 | 1,427 | 0.50 | 0.598 | 0.006 (−0.016, 0.027) | 0.646 | 0.016 (−0.022, 0.054) |
| es | 4 | 34 | 0.44 | 0.733 | 0.104 (−0.096, 0.243) | 0.732 | 0.143 (−0.111, 0.287) |

**By learner activity, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Learner activity | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, Very basic baseline | Calibration, Very basic baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 21 | 21 | 0.43 | 0.657 | 0.050 (−0.141, 0.247) | 0.634 | 0.057 (−0.128, 0.252) |
| 2-4 | 37 | 107 | 0.44 | 0.675 | 0.068 (0.001, 0.140) | 0.664 | 0.086 (0.012, 0.166) |
| 5-10 | 28 | 210 | 0.54 | 0.653 | −0.002 (−0.065, 0.057) | 0.670 | −0.021 (−0.101, 0.054) |
| 11+ | 57 | 1,133 | 0.50 | 0.586 | 0.004 (−0.022, 0.029) | 0.644 | 0.020 (−0.027, 0.067) |
