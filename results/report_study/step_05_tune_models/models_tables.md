**Scores on the 5 outer folds** (settings: evaluated per outer fold, mean of the 5; inner: the log loss of the chosen settings on their inner splits, pooled; difference: the model minus the very basic baseline chosen in each outer fold, paired by answer, with a 95% learner-bootstrap interval, below 0: the model is better; folds: in how many of the 5 the model is lower. DKT, three seeds: DKT's chosen settings fitted with three seeds, so it has no search of its own and its inner log loss is that of the three-seed average at the setting chosen with one seed)

| Model | Settings | Inner log loss, new wording | Log loss, new wording | Difference, new wording | Folds | Log loss, near matches | Log loss, all | Difference, all | AUC, new wording | Calibration error, new wording |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Very basic baseline | 4 | 0.673 | 0.673 |  |  | 0.599 | 0.658 |  | 0.602 | 0.038 |
| BKT | 3 | 0.667 | 0.666 | −0.006 (−0.016, 0.002) | 4 | 0.576 | 0.649 | −0.010 (−0.018, −0.003) | 0.627 | 0.023 |
| Rasch | 6 | 0.678 | 0.679 | 0.007 (−0.011, 0.021) | 1 | 0.530 | 0.651 | −0.008 (−0.023, 0.004) | 0.582 | 0.019 |
| AFM | 6 | 0.658 | 0.659 | −0.014 (−0.031, −0.002) | 5 | 0.565 | 0.641 | −0.018 (−0.032, −0.007) | 0.641 | 0.037 |
| PFA | 6 | 0.664 | 0.664 | −0.009 (−0.020, −0.001) | 5 | 0.583 | 0.648 | −0.010 (−0.020, −0.003) | 0.630 | 0.028 |
| Logistic | 140 | 0.648 | 0.651 | −0.021 (−0.035, −0.010) | 5 | 0.501 | 0.622 | −0.036 (−0.049, −0.025) | 0.657 | 0.022 |
| DKT, three seeds |  | 0.656 | 0.656 | −0.016 (−0.027, −0.008) | 5 | 0.565 | 0.639 | −0.020 (−0.029, −0.012) | 0.644 | 0.018 |
| Language model | 4 | 0.652 | 0.645 | −0.027 (−0.042, −0.015) | 5 | 0.496 | 0.616 | −0.042 (−0.055, −0.031) | 0.662 | 0.021 |
| DKT, one seed | 204 | 0.656 | 0.662 | −0.011 (−0.023, −0.001) | 5 | 0.567 | 0.643 | −0.015 (−0.026, −0.006) | 0.643 | 0.037 |

**Difference from the very basic baseline on new wording, by the learner's number of earlier answers** (paired by answer, 95% learner-bootstrap interval; first row: the baseline's log loss)

| Model | 0–2 (1,185 answers) | 3–9 (1,554 answers) | 10–49 (2,072 answers) | 50+ (619 answers) |
| --- | ---: | ---: | ---: | ---: |
| Very basic baseline | 0.675 | 0.672 | 0.673 | 0.666 |
| BKT | 0.001 (−0.004, 0.006) | −0.004 (−0.012, 0.003) | −0.013 (−0.028, 0.001) | −0.006 (−0.052, 0.030) |
| Rasch | 0.024 (0.010, 0.037) | 0.013 (−0.002, 0.028) | −0.002 (−0.026, 0.017) | −0.015 (−0.096, 0.047) |
| AFM | 0.002 (−0.007, 0.011) | −0.005 (−0.018, 0.006) | −0.020 (−0.041, −0.001) | −0.045 (−0.120, 0.003) |
| PFA | −0.001 (−0.004, 0.003) | −0.004 (−0.009, 0.001) | −0.015 (−0.029, −0.003) | −0.015 (−0.086, 0.039) |
| Logistic | 0.003 (−0.010, 0.016) | −0.017 (−0.031, −0.003) | −0.029 (−0.049, −0.012) | −0.055 (−0.113, −0.012) |
| DKT, three seeds | −0.002 (−0.008, 0.004) | −0.014 (−0.022, −0.005) | −0.022 (−0.037, −0.008) | −0.034 (−0.075, −0.004) |
| Language model | −0.003 (−0.016, 0.010) | −0.024 (−0.038, −0.009) | −0.035 (−0.057, −0.015) | −0.056 (−0.117, −0.006) |
| DKT, one seed | 0.000 (−0.007, 0.006) | −0.010 (−0.021, 0.000) | −0.013 (−0.030, 0.003) | −0.026 (−0.077, 0.012) |

**Settings chosen in each outer fold** (only the settings the model reads: DKT's text settings are the logistic's of the same fold)

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
| --- | --- | --- | --- | --- | --- |
| Very basic baseline | baseline format_rate | baseline format_rate | baseline format_rate | baseline format_rate | baseline format_rate |
| BKT | skill format | skill format | skill format | skill format | skill format |
| Rasch | C 0.1 | C 1.0 | C 0.1 | C 0.1 | C 0.1 |
| AFM | C 0.1 | C 1.0 | C 1.0 | C 0.1 | C 1.0 |
| PFA | C 0.1 | C 0.1 | C 0.1 | C 0.01 | C 0.1 |
| Logistic | input set H+S+T+R, text encoder azure, text fields three_fields, components per field 8, neighbours k 10, neighbour weight power 6, C 0.01 | input set H+S+T+R, text encoder tfidf, text fields stem, components per field 4, neighbours k 5, neighbour weight power 6, C 0.01 | input set H+S+T+R, text encoder e5, text fields three_fields, components per field 4, neighbours k 20, neighbour weight power 6, C 0.01 | input set H+S+T, text encoder azure, text fields stem, components per field 4, C 0.01 | input set H+S+T+R, text encoder e5, text fields three_fields, components per field 16, neighbours k 10, neighbour weight power 6, C 0.01 |
| DKT, one seed | width 16, weight decay 1.0, epochs 2, exercise features False | width 8, weight decay 1.0, epochs 6, exercise features False | width 16, weight decay 1.0, epochs 6, exercise features False | width 16, weight decay 1.0, epochs 2, exercise features False | width 16, weight decay 1.0, epochs 3, exercise features False |
| Language model | context tokens 2048, learning rate 0.0002 | context tokens 2048, learning rate 0.0002 | context tokens 2048, learning rate 0.0002 | context tokens 2048, learning rate 0.0002 | context tokens 2048, learning rate 0.0002 |

**Best literature baseline** (lowest log loss on new wording): AFM.
