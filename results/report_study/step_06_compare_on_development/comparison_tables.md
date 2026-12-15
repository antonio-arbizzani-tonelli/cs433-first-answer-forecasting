**Primary comparisons on the 5 outer folds** (first minus second model, log loss, paired by answer, with a 95% learner-bootstrap interval; folds: in how many of 5 the first is lower; p: Holm-adjusted over the 12 comparisons)

| Comparison | New wording | Folds | p | All activities | Folds | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic − Very basic baseline | −0.021 (−0.035, −0.010) | 5 | < 0.01 | −0.036 (−0.049, −0.025) | 5 | < 0.01 |
| DKT, three seeds − Very basic baseline | −0.016 (−0.027, −0.008) | 5 | < 0.01 | −0.020 (−0.029, −0.012) | 5 | < 0.01 |
| Language model − Very basic baseline | −0.027 (−0.042, −0.015) | 5 | < 0.01 | −0.042 (−0.055, −0.031) | 5 | < 0.01 |
| Logistic − DKT, three seeds | −0.005 (−0.011, 0.001) | 3 | 0.183 | −0.017 (−0.023, −0.010) | 5 | < 0.01 |
| Logistic − Language model | 0.006 (−0.001, 0.013) | 2 | 0.183 | 0.006 (0.000, 0.012) | 2 | 0.183 |
| DKT, three seeds − Language model | 0.011 (0.004, 0.019) | 1 | 0.015 | 0.022 (0.015, 0.029) | 0 | < 0.01 |

**Each main model against the best literature baseline, AFM** (secondary)

| Main model | New wording | All activities |
| --- | ---: | ---: |
| Logistic | −0.008 (−0.015, 0.000) | −0.019 (−0.026, −0.011) |
| DKT, three seeds | −0.003 (−0.009, 0.005) | −0.002 (−0.008, 0.004) |
| Language model | −0.014 (−0.022, −0.006) | −0.025 (−0.032, −0.017) |

**Scores on the 5 outer folds** (AUC: mean over the folds)

| Model | Log loss, new wording | Log loss, all | AUC, new wording | RMSE, new wording | Accuracy, new wording | Calibration error, new wording | Calibration error, all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base rate | 0.691 | 0.693 | 0.500 | 0.499 | 0.544 | 0.024 | 0.000 |
| Very basic baseline | 0.673 | 0.658 | 0.602 | 0.490 | 0.556 | 0.038 | 0.014 |
| BKT | 0.666 | 0.649 | 0.627 | 0.486 | 0.597 | 0.023 | 0.014 |
| Rasch | 0.679 | 0.651 | 0.582 | 0.493 | 0.566 | 0.019 | 0.034 |
| AFM | 0.659 | 0.641 | 0.641 | 0.483 | 0.608 | 0.037 | 0.019 |
| PFA | 0.664 | 0.648 | 0.630 | 0.485 | 0.601 | 0.028 | 0.021 |
| Logistic | 0.651 | 0.622 | 0.657 | 0.479 | 0.617 | 0.022 | 0.020 |
| DKT, three seeds | 0.656 | 0.639 | 0.644 | 0.482 | 0.608 | 0.018 | 0.019 |
| Language model | 0.645 | 0.616 | 0.662 | 0.477 | 0.612 | 0.021 | 0.017 |

**Difference from the very basic baseline on new wording, by exercise kind** (secondary; first row: the baseline's log loss)

| Model | choose one answer (650 answers) | several parts (2,791 answers) | write the answer (1,989 answers) |
| --- | ---: | ---: | ---: |
| Very basic baseline | 0.566 | 0.682 | 0.695 |
| Logistic | −0.007 (−0.024, 0.009) | −0.022 (−0.039, −0.007) | −0.026 (−0.044, −0.010) |
| DKT, three seeds | −0.008 (−0.019, 0.003) | −0.018 (−0.031, −0.008) | −0.016 (−0.029, −0.006) |
| Language model | −0.003 (−0.023, 0.020) | −0.032 (−0.050, −0.018) | −0.029 (−0.048, −0.012) |

**Recommended model**

Chosen by the rule in each outer fold: fold 1: Logistic, fold 2: Logistic, fold 3: Logistic, fold 4: Logistic, fold 5: Logistic. Nested score of the procedure: 0.651 on new wording, 0.622 on all activities.

Final rule on the 5 development folds (a model replaces the current choice when lower on new wording by at least 0.002 with an interval below 0, and not higher on all activities by more than 0.001):

| Model | Current choice | Difference, new wording | Difference, all | Replaces |
| --- | --- | ---: | ---: | --- |
| BKT | Very basic baseline | −0.006 (−0.016, 0.002) | −0.010 (−0.018, −0.003) | no |
| Rasch | Very basic baseline | 0.005 (−0.010, 0.018) | −0.006 (−0.018, 0.005) | no |
| AFM | Very basic baseline | −0.016 (−0.035, −0.002) | −0.022 (−0.038, −0.009) | yes |
| PFA | AFM | 0.006 (−0.002, 0.015) | 0.011 (0.003, 0.019) | no |
| Logistic | AFM | −0.010 (−0.017, −0.002) | −0.022 (−0.029, −0.014) | yes |
| DKT, three seeds | Logistic | 0.010 (0.004, 0.016) | 0.025 (0.018, 0.031) | no |
| Language model | Logistic | −0.002 (−0.009, 0.005) | 0.002 (−0.004, 0.008) | no |

**Recommended:** Logistic, final setting {"input_set": "H+S+T+R", "text_encoder": "e5", "text_fields": "three_fields", "components_per_field": 4, "neighbours_k": 20, "neighbour_weight_power": 4, "C": 0.01}. Without its margins the rule recommends Logistic.
