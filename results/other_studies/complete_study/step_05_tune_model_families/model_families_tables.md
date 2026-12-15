**Scores on the 5 outer folds** (inner: the log loss of the chosen settings on their inner splits, the answers of the 20 inner splits pooled; AUC: mean over the folds; difference: the family minus the very basic baseline chosen in each outer fold, paired by answer, with a 95% learner-bootstrap interval, below 0: the family is better; folds: in how many of the 5 outer folds the family is lower; settings: settings evaluated per outer fold, mean of the 5)

| Family | Settings | Inner log loss, new wording | Log loss, new wording | Outer minus inner | Difference, new wording | Folds | Log loss, near matches | Log loss, all | Difference, all | AUC, new wording | Calibration error, new wording |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Very basic baseline | 4 | 0.673 | 0.673 | 0.000 | | | 0.599 | 0.658 |  | 0.602 | 0.038 |
| BKT | 3 | 0.667 | 0.666 | −0.001 | −0.006 (−0.016, 0.002) | 4 | 0.576 | 0.649 | −0.010 (−0.018, −0.003) | 0.627 | 0.023 |
| Rasch | 6 | 0.678 | 0.679 | +0.002 | 0.007 (−0.011, 0.021) | 1 | 0.530 | 0.651 | −0.008 (−0.023, 0.004) | 0.582 | 0.019 |
| AFM | 6 | 0.658 | 0.659 | +0.002 | −0.014 (−0.031, −0.002) | 5 | 0.565 | 0.641 | −0.018 (−0.032, −0.007) | 0.641 | 0.037 |
| PFA | 6 | 0.664 | 0.664 | 0.000 | −0.009 (−0.020, −0.001) | 5 | 0.583 | 0.648 | −0.010 (−0.020, −0.003) | 0.630 | 0.028 |
| Logistic | 140 | 0.648 | 0.651 | +0.004 | −0.021 (−0.035, −0.010) | 5 | 0.501 | 0.622 | −0.036 (−0.049, −0.025) | 0.657 | 0.022 |
| Matrix factorization | 13 | 0.675 | 0.677 | +0.002 | 0.004 (−0.015, 0.020) | 1 | 0.485 | 0.640 | −0.018 (−0.036, −0.004) | 0.592 | 0.031 |
| Hierarchical | 491 | 0.659 | 0.663 | +0.004 | −0.010 (−0.027, 0.004) | 4 | 0.477 | 0.627 | −0.031 (−0.046, −0.019) | 0.626 | 0.017 |
| Boosted trees | 324 | 0.649 | 0.654 | +0.004 | −0.019 (−0.035, −0.008) | 5 | 0.508 | 0.625 | −0.033 (−0.047, −0.022) | 0.649 | 0.016 |
| MLP | 168 | 0.647 | 0.651 | +0.004 | −0.021 (−0.035, −0.009) | 5 | 0.499 | 0.622 | −0.036 (−0.050, −0.025) | 0.655 | 0.024 |
| DKT | 204 | 0.656 | 0.662 | +0.006 | −0.011 (−0.023, −0.001) | 5 | 0.567 | 0.643 | −0.015 (−0.026, −0.006) | 0.643 | 0.037 |
| SAKT | 209 | 0.661 | 0.669 | +0.008 | −0.004 (−0.013, 0.004) | 3 | 0.575 | 0.650 | −0.008 (−0.016, −0.001) | 0.632 | 0.039 |
| simpleKT | 204 | 0.661 | 0.665 | +0.004 | −0.007 (−0.020, 0.002) | 4 | 0.543 | 0.642 | −0.017 (−0.028, −0.008) | 0.638 | 0.033 |
| AKT | 170 | 0.665 | 0.671 | +0.006 | −0.002 (−0.008, 0.004) | 3 | 0.547 | 0.647 | −0.012 (−0.018, −0.005) | 0.622 | 0.034 |
| EERNN | 182 | 0.655 | 0.665 | +0.009 | −0.008 (−0.020, 0.002) | 4 | 0.526 | 0.638 | −0.020 (−0.031, −0.011) | 0.635 | 0.024 |
| EKT | 221 | 0.660 | 0.670 | +0.011 | −0.003 (−0.009, 0.004) | 4 | 0.543 | 0.646 | −0.013 (−0.020, −0.007) | 0.624 | 0.043 |
| SmolLM2-360M | 1 | 0.688 | 0.681 | −0.006 | 0.009 (−0.004, 0.021) | 0 | 0.579 | 0.662 | 0.003 (−0.008, 0.013) | 0.595 | 0.037 |
| Qwen2.5-0.5B | 1 | 0.677 | 0.667 | −0.010 | −0.006 (−0.015, 0.002) | 3 | 0.498 | 0.634 | −0.024 (−0.034, −0.015) | 0.622 | 0.020 |
| Llama 3.2 1B | 1 | 0.676 | 0.666 | −0.010 | −0.006 (−0.019, 0.005) | 4 | 0.520 | 0.638 | −0.020 (−0.032, −0.010) | 0.623 | 0.022 |
| Average of two |  | 0.647 | 0.652 | +0.005 | −0.021 (−0.035, −0.010) | 5 | 0.500 | 0.622 | −0.036 (−0.049, −0.025) | 0.655 | 0.026 |

**Other scores on the 5 outer folds** (AUC: mean over the folds; per-learner log loss: the mean of each learner's mean, so that every learner counts once)

| Family | AUC, all | RMSE, new wording | RMSE, all | Accuracy, new wording | Accuracy, all | Calibration error, all | Per-learner log loss, new wording | Per-learner log loss, all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Very basic baseline | 0.642 | 0.490 | 0.483 | 0.556 | 0.586 | 0.014 | 0.685 | 0.669 |
| BKT | 0.663 | 0.486 | 0.478 | 0.597 | 0.620 | 0.014 | 0.680 | 0.661 |
| Rasch | 0.660 | 0.493 | 0.479 | 0.566 | 0.607 | 0.034 | 0.693 | 0.669 |
| AFM | 0.679 | 0.483 | 0.474 | 0.608 | 0.633 | 0.019 | 0.677 | 0.659 |
| PFA | 0.667 | 0.485 | 0.478 | 0.601 | 0.625 | 0.021 | 0.679 | 0.661 |
| Logistic | 0.704 | 0.479 | 0.466 | 0.617 | 0.646 | 0.020 | 0.671 | 0.643 |
| Matrix factorization | 0.667 | 0.492 | 0.475 | 0.568 | 0.611 | 0.019 | 0.689 | 0.660 |
| Hierarchical | 0.690 | 0.485 | 0.469 | 0.585 | 0.622 | 0.022 | 0.686 | 0.654 |
| Boosted trees | 0.699 | 0.481 | 0.467 | 0.607 | 0.638 | 0.014 | 0.676 | 0.647 |
| MLP | 0.703 | 0.480 | 0.466 | 0.614 | 0.644 | 0.018 | 0.670 | 0.643 |
| DKT | 0.684 | 0.485 | 0.476 | 0.593 | 0.620 | 0.027 | 0.674 | 0.657 |
| SAKT | 0.674 | 0.488 | 0.479 | 0.590 | 0.618 | 0.022 | 0.676 | 0.658 |
| simpleKT | 0.684 | 0.486 | 0.475 | 0.607 | 0.633 | 0.024 | 0.681 | 0.654 |
| AKT | 0.673 | 0.489 | 0.478 | 0.579 | 0.612 | 0.017 | 0.688 | 0.664 |
| EERNN | 0.684 | 0.486 | 0.473 | 0.597 | 0.627 | 0.018 | 0.681 | 0.657 |
| EKT | 0.673 | 0.488 | 0.477 | 0.593 | 0.623 | 0.033 | 0.684 | 0.658 |
| SmolLM2-360M | 0.641 | 0.494 | 0.484 | 0.576 | 0.606 | 0.019 | 0.687 | 0.665 |
| Qwen2.5-0.5B | 0.682 | 0.487 | 0.472 | 0.587 | 0.623 | 0.015 | 0.678 | 0.645 |
| Llama 3.2 1B | 0.676 | 0.487 | 0.474 | 0.592 | 0.623 | 0.011 | 0.676 | 0.649 |
| Average of two | 0.703 | 0.480 | 0.466 | 0.617 | 0.646 | 0.019 | 0.672 | 0.644 |

**Log loss on new wording in each outer fold**

| Family | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Very basic baseline | 0.688 | 0.670 | 0.679 | 0.670 | 0.662 |
| BKT | 0.687 | 0.655 | 0.681 | 0.663 | 0.654 |
| Rasch | 0.682 | 0.672 | 0.685 | 0.676 | 0.683 |
| AFM | 0.677 | 0.645 | 0.675 | 0.655 | 0.652 |
| PFA | 0.685 | 0.652 | 0.672 | 0.659 | 0.660 |
| Logistic | 0.656 | 0.647 | 0.656 | 0.651 | 0.648 |
| Matrix factorization | 0.676 | 0.671 | 0.685 | 0.676 | 0.679 |
| Hierarchical | 0.665 | 0.655 | 0.668 | 0.663 | 0.665 |
| Boosted trees | 0.665 | 0.644 | 0.665 | 0.653 | 0.646 |
| MLP | 0.656 | 0.647 | 0.656 | 0.652 | 0.648 |
| DKT | 0.670 | 0.652 | 0.673 | 0.663 | 0.655 |
| SAKT | 0.670 | 0.652 | 0.678 | 0.678 | 0.668 |
| simpleKT | 0.670 | 0.656 | 0.674 | 0.671 | 0.659 |
| AKT | 0.675 | 0.669 | 0.686 | 0.666 | 0.662 |
| EERNN | 0.676 | 0.656 | 0.675 | 0.656 | 0.666 |
| EKT | 0.686 | 0.672 | 0.671 | 0.666 | 0.659 |
| SmolLM2-360M | 0.689 | 0.678 | 0.695 | 0.679 | 0.671 |
| Qwen2.5-0.5B | 0.687 | 0.652 | 0.680 | 0.660 | 0.664 |
| Llama 3.2 1B | 0.674 | 0.663 | 0.687 | 0.661 | 0.653 |
| Average of two | 0.656 | 0.647 | 0.659 | 0.651 | 0.647 |

**Difference from the very basic baseline on new wording, by the learner's number of earlier answers** (paired by answer, with a 95% learner-bootstrap interval; first row: the baseline's log loss)

| Family | 0 earlier (463 answers) | 1–2 earlier (722 answers) | 3–9 earlier (1,554 answers) | 10–49 earlier (2,072 answers) | 50+ earlier (619 answers) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Very basic baseline | 0.669 | 0.679 | 0.672 | 0.673 | 0.666 |
| BKT | −0.004 (−0.011, 0.003) | 0.004 (−0.003, 0.012) | −0.004 (−0.012, 0.003) | −0.013 (−0.028, 0.001) | −0.006 (−0.052, 0.030) |
| Rasch | 0.028 (0.007, 0.047) | 0.021 (0.003, 0.040) | 0.013 (−0.002, 0.028) | −0.002 (−0.026, 0.017) | −0.015 (−0.096, 0.047) |
| AFM | −0.006 (−0.013, 0.000) | 0.007 (−0.007, 0.020) | −0.005 (−0.018, 0.006) | −0.020 (−0.041, −0.001) | −0.045 (−0.120, 0.003) |
| PFA | −0.003 (−0.008, 0.002) | 0.001 (−0.004, 0.006) | −0.004 (−0.009, 0.001) | −0.015 (−0.029, −0.003) | −0.015 (−0.086, 0.039) |
| Logistic | 0.003 (−0.015, 0.021) | 0.003 (−0.015, 0.021) | −0.017 (−0.031, −0.003) | −0.029 (−0.049, −0.012) | −0.055 (−0.113, −0.012) |
| Matrix factorization | 0.024 (0.004, 0.042) | 0.020 (−0.002, 0.041) | 0.010 (−0.009, 0.028) | −0.003 (−0.030, 0.018) | −0.016 (−0.098, 0.045) |
| Hierarchical | 0.013 (−0.005, 0.031) | 0.009 (−0.007, 0.026) | −0.003 (−0.017, 0.010) | −0.021 (−0.045, −0.001) | −0.028 (−0.104, 0.028) |
| Boosted trees | 0.003 (−0.013, 0.018) | −0.001 (−0.015, 0.013) | −0.016 (−0.029, −0.003) | −0.023 (−0.043, −0.005) | −0.050 (−0.117, −0.007) |
| MLP | 0.004 (−0.013, 0.021) | 0.003 (−0.013, 0.021) | −0.017 (−0.031, −0.002) | −0.029 (−0.049, −0.011) | −0.054 (−0.113, −0.010) |
| DKT | −0.003 (−0.010, 0.004) | 0.002 (−0.007, 0.011) | −0.010 (−0.021, 0.000) | −0.013 (−0.030, 0.003) | −0.026 (−0.077, 0.012) |
| SAKT | −0.009 (−0.025, 0.008) | 0.011 (−0.002, 0.024) | −0.004 (−0.014, 0.005) | −0.008 (−0.020, 0.004) | −0.007 (−0.047, 0.020) |
| simpleKT | 0.001 (−0.016, 0.018) | 0.012 (−0.004, 0.029) | −0.005 (−0.016, 0.006) | −0.012 (−0.028, 0.001) | −0.025 (−0.079, 0.008) |
| AKT | 0.003 (−0.008, 0.015) | 0.010 (−0.003, 0.024) | −0.003 (−0.012, 0.006) | −0.007 (−0.018, 0.004) | −0.001 (−0.016, 0.014) |
| EERNN | −0.001 (−0.015, 0.013) | 0.010 (−0.005, 0.026) | −0.005 (−0.017, 0.007) | −0.011 (−0.027, 0.003) | −0.033 (−0.089, 0.004) |
| EKT | 0.005 (−0.009, 0.020) | 0.001 (−0.012, 0.013) | 0.002 (−0.008, 0.011) | −0.007 (−0.018, 0.003) | −0.008 (−0.028, 0.013) |
| SmolLM2-360M | 0.023 (−0.005, 0.051) | 0.028 (0.006, 0.051) | 0.007 (−0.009, 0.023) | 0.002 (−0.018, 0.019) | 0.004 (−0.049, 0.054) |
| Qwen2.5-0.5B | −0.007 (−0.025, 0.010) | −0.002 (−0.017, 0.013) | −0.007 (−0.020, 0.005) | −0.004 (−0.018, 0.008) | −0.012 (−0.046, 0.016) |
| Llama 3.2 1B | 0.008 (−0.013, 0.029) | 0.012 (−0.005, 0.030) | −0.005 (−0.020, 0.010) | −0.013 (−0.032, 0.003) | −0.019 (−0.063, 0.021) |
| Average of two | 0.004 (−0.013, 0.022) | 0.003 (−0.013, 0.021) | −0.017 (−0.031, −0.002) | −0.028 (−0.048, −0.011) | −0.054 (−0.113, −0.012) |

**Settings chosen in each outer fold** (the text and neighbour settings that other families take from the logistic family are in its row only)

| Family | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
| --- | --- | --- | --- | --- | --- |
| Very basic baseline | format rate | format rate | format rate | format rate | format rate |
| BKT | format | format | format | format | format |
| Rasch | C 0.1 | C 1.0 | C 0.1 | C 0.1 | C 0.1 |
| AFM | C 0.1 | C 1.0 | C 1.0 | C 0.1 | C 1.0 |
| PFA | C 0.1 | C 0.1 | C 0.1 | C 0.01 | C 0.1 |
| Logistic | H+S+T+R, azure, three fields, 8 components, k 10, p 6, C 0.01 | H+S+T+R, tfidf, stem, 4 components, k 5, p 6, C 0.01 | H+S+T+R, e5, three fields, 4 components, k 20, p 6, C 0.01 | H+S+T, azure, stem, 4 components, k 10, p 4, C 0.01 | H+S+T+R, e5, three fields, 16 components, k 10, p 6, C 0.01 |
| Matrix factorization | factors 1, penalty 1.0 | factors 1, penalty 1.0 | factors 1, penalty 1.0 | factors 1, penalty 10.0 | factors 1, penalty 1.0 |
| Hierarchical | tau ability 0.562, tau item 1.0, text components 8, tau text 0.2 | tau ability 0.562, tau item 0.297, text components 256, tau text 0.025 | tau ability 0.562, tau item 1.0, text components 8, tau text 0.1 | tau ability 0.562, tau item 0.667, text components 32, tau text 0.05 | tau ability 0.562, tau item 1.0, text components 16, tau text 0.1 |
| Boosted trees | H+S, leaves 2, iterations 33, learning rate 0.333 | H+S+T+R, leaves 2, iterations 300, learning rate 0.1 | H+S+T+R+L, leaves 2, iterations 100, learning rate 0.333 | H+S+T, leaves 2, iterations 300, learning rate 0.1 | H+S+T+R, leaves 2, iterations 300, learning rate 0.1 |
| MLP | H+S+T+R, width 4, alpha 100.0 | H+S+T+R, width 64, alpha 100.0 | H+S+T+R, width 2, alpha 100.0 | H+S+T, width 8, alpha 100.0 | H+S+T+R, width 4, alpha 100.0 |
| DKT | width 16, weight decay 1.0, epochs 2, exercise features no | width 8, weight decay 1.0, epochs 6, exercise features no | width 16, weight decay 1.0, epochs 6, exercise features no | width 16, weight decay 1.0, epochs 2, exercise features no | width 16, weight decay 1.0, epochs 3, exercise features no |
| SAKT | width 16, weight decay 1.0, epochs 2, exercise features no | width 16, weight decay 1.0, epochs 2, exercise features no | width 16, weight decay 1.0, epochs 9, exercise features no | width 16, weight decay 0.001, epochs 1, exercise features no | width 16, weight decay 1.0, epochs 3, exercise features no |
| simpleKT | width 16, weight decay 1.0, epochs 2, exercise features no | width 8, weight decay 1.0, epochs 3, exercise features no | width 16, weight decay 1.0, epochs 2, exercise features no | width 32, weight decay 1.0, epochs 1, exercise features yes | width 16, weight decay 1.0, epochs 3, exercise features no |
| AKT | width 16, weight decay 1.0, epochs 2, exercise features no | width 32, weight decay 0.01, epochs 1, exercise features yes | width 16, weight decay 1.0, epochs 1, exercise features no | width 16, weight decay 0.01, epochs 3, exercise features yes | width 16, weight decay 1.0, epochs 3, exercise features no |
| EERNN | width 8, weight decay 1.0, epochs 6, exercise features no | width 16, weight decay 0.1, epochs 2, exercise features no | width 16, weight decay 0.1, epochs 6, exercise features no | width 8, weight decay 1.0, epochs 9, exercise features no | width 32, weight decay 0.01, epochs 3, exercise features no |
| EKT | width 8, weight decay 1.0, epochs 9, exercise features no | width 32, weight decay 1.0, epochs 2, exercise features no | width 8, weight decay 1.0, epochs 2, exercise features no | width 16, weight decay 0.1, epochs 9, exercise features no | width 8, weight decay 1.0, epochs 3, exercise features no |
| SmolLM2-360M | fixed recipe | fixed recipe | fixed recipe | fixed recipe | fixed recipe |
| Qwen2.5-0.5B | fixed recipe | fixed recipe | fixed recipe | fixed recipe | fixed recipe |
| Llama 3.2 1B | fixed recipe | fixed recipe | fixed recipe | fixed recipe | fixed recipe |
| Average of two | MLP + Logistic | MLP + Logistic | Boosted trees + MLP | MLP + Logistic | MLP + Logistic |

**Grids widened at a chosen edge** (number of steps added, per setting; grid before widening and after)

| Family | Outer fold | Steps added | Before | After |
| --- | --- | --- | --- | --- |
| Logistic | outer fold 1 | neighbours k: 1 | [10, 20, 40, 80, 160] | [5, 10, 20, 40, 80, 160] |
| Logistic | outer fold 2 | neighbours k: 2 | [10, 20, 40, 80, 160] | [2, 5, 10, 20, 40, 80, 160] |
| Logistic | outer fold 5 | neighbours k: 1 | [10, 20, 40, 80, 160] | [5, 10, 20, 40, 80, 160] |
| Matrix factorization | outer fold 4 | penalty: 1 | [10.0, 1.0, 0.1, 0.01] | [100.0, 10.0, 1.0, 0.1, 0.01] |
| Hierarchical | outer fold 1 | tau ability: 2, tau item: 1, text components: 1, tau text: 1 | [0.75, 1.0, 1.5]; [1.0, 1.5, 2.0, 3.0]; [8, 16, 32]; [0.05, 0.1, 0.2] | [0.421, 0.562, 0.75, 1.0, 1.5]; [0.667, 1.0, 1.5, 2.0, 3.0]; [4, 8, 16, 32]; [0.05, 0.1, 0.2, 0.4] |
| Hierarchical | outer fold 2 | tau ability: 2, text components: 3, tau text: 2, tau item: 3 | [0.75, 1.0, 1.5]; [8, 16, 32]; [0.05, 0.1, 0.2]; [1.0, 1.5, 2.0, 3.0] | [0.421, 0.562, 0.75, 1.0, 1.5]; [8, 16, 32, 64, 128, 256]; [0.0125, 0.025, 0.05, 0.1, 0.2]; [0.297, 0.445, 0.667, 1.0, 1.5, 2.0, 3.0] |
| Hierarchical | outer fold 3 | tau ability: 2, tau item: 1, text components: 1 | [0.75, 1.0, 1.5]; [1.0, 1.5, 2.0, 3.0]; [8, 16, 32] | [0.421, 0.562, 0.75, 1.0, 1.5]; [0.667, 1.0, 1.5, 2.0, 3.0]; [4, 8, 16, 32] |
| Hierarchical | outer fold 4 | tau ability: 2, tau item: 2, text components: 1, tau text: 1 | [0.75, 1.0, 1.5]; [1.0, 1.5, 2.0, 3.0]; [8, 16, 32]; [0.05, 0.1, 0.2] | [0.421, 0.562, 0.75, 1.0, 1.5]; [0.445, 0.667, 1.0, 1.5, 2.0, 3.0]; [8, 16, 32, 64]; [0.025, 0.05, 0.1, 0.2] |
| Hierarchical | outer fold 5 | tau ability: 2, tau item: 1 | [0.75, 1.0, 1.5]; [1.0, 1.5, 2.0, 3.0] | [0.421, 0.562, 0.75, 1.0, 1.5]; [0.667, 1.0, 1.5, 2.0, 3.0] |
| Boosted trees | outer fold 1 | iterations: 2, learning rate: 2 | [100, 300, 1000]; [0.01, 0.03, 0.1] | [11, 33, 100, 300, 1000]; [0.01, 0.03, 0.1, 0.333, 1.11] |
| Boosted trees | outer fold 2 | learning rate: 1 | [0.01, 0.03, 0.1] | [0.01, 0.03, 0.1, 0.333] |
| Boosted trees | outer fold 3 | learning rate: 2, iterations: 1 | [0.01, 0.03, 0.1]; [100, 300, 1000] | [0.01, 0.03, 0.1, 0.333, 1.11]; [33, 100, 300, 1000] |
| Boosted trees | outer fold 4 | learning rate: 1 | [0.01, 0.03, 0.1] | [0.01, 0.03, 0.1, 0.333] |
| Boosted trees | outer fold 5 | learning rate: 1 | [0.01, 0.03, 0.1] | [0.01, 0.03, 0.1, 0.333] |
| MLP | outer fold 1 | width: 2, alpha: 1 | [8, 16, 64]; [100.0, 10.0, 1.0, 0.1, 0.01, 0.001] | [2, 4, 8, 16, 64]; [1000.0, 100.0, 10.0, 1.0, 0.1, 0.01, 0.001] |
| MLP | outer fold 2 | width: 1, alpha: 1 | [8, 16, 64]; [100.0, 10.0, 1.0, 0.1, 0.01, 0.001] | [8, 16, 64, 256]; [1000.0, 100.0, 10.0, 1.0, 0.1, 0.01, 0.001] |
| MLP | outer fold 3 | width: 3, alpha: 1 | [8, 16, 64]; [100.0, 10.0, 1.0, 0.1, 0.01, 0.001] | [1, 2, 4, 8, 16, 64]; [1000.0, 100.0, 10.0, 1.0, 0.1, 0.01, 0.001] |
| MLP | outer fold 4 | width: 1, alpha: 1 | [8, 16, 64]; [100.0, 10.0, 1.0, 0.1, 0.01, 0.001] | [4, 8, 16, 64]; [1000.0, 100.0, 10.0, 1.0, 0.1, 0.01, 0.001] |
| MLP | outer fold 5 | width: 2, alpha: 1 | [8, 16, 64]; [100.0, 10.0, 1.0, 0.1, 0.01, 0.001] | [2, 4, 8, 16, 64]; [1000.0, 100.0, 10.0, 1.0, 0.1, 0.01, 0.001] |
| DKT | outer fold 1 | weight decay: 2 | [0.1, 0.01, 0.001] | [10.0, 1.0, 0.1, 0.01, 0.001] |
| DKT | outer fold 2 | weight decay: 2, width: 1 | [0.1, 0.01, 0.001]; [8, 16, 32] | [10.0, 1.0, 0.1, 0.01, 0.001]; [4, 8, 16, 32] |
| DKT | outer fold 3 | weight decay: 2 | [0.1, 0.01, 0.001] | [10.0, 1.0, 0.1, 0.01, 0.001] |
| DKT | outer fold 4 | weight decay: 2 | [0.1, 0.01, 0.001] | [10.0, 1.0, 0.1, 0.01, 0.001] |
| DKT | outer fold 5 | width: 1, weight decay: 2 | [8, 16, 32]; [0.1, 0.01, 0.001] | [4, 8, 16, 32]; [10.0, 1.0, 0.1, 0.01, 0.001] |
| SAKT | outer fold 1 | width: 1, weight decay: 2 | [8, 16, 32]; [0.1, 0.01, 0.001] | [4, 8, 16, 32]; [10.0, 1.0, 0.1, 0.01, 0.001] |
| SAKT | outer fold 2 | weight decay: 2 | [0.1, 0.01, 0.001] | [10.0, 1.0, 0.1, 0.01, 0.001] |
| SAKT | outer fold 3 | width: 1, weight decay: 2 | [8, 16, 32]; [0.1, 0.01, 0.001] | [4, 8, 16, 32]; [10.0, 1.0, 0.1, 0.01, 0.001] |
| SAKT | outer fold 4 | weight decay: 1 | [0.1, 0.01, 0.001] | [0.1, 0.01, 0.001, 0.0001] |
| SAKT | outer fold 5 | width: 1, weight decay: 2 | [8, 16, 32]; [0.1, 0.01, 0.001] | [4, 8, 16, 32]; [10.0, 1.0, 0.1, 0.01, 0.001] |
| simpleKT | outer fold 1 | weight decay: 2 | [0.1, 0.01, 0.001] | [10.0, 1.0, 0.1, 0.01, 0.001] |
| simpleKT | outer fold 2 | width: 1, weight decay: 2 | [8, 16, 32]; [0.1, 0.01, 0.001] | [4, 8, 16, 32]; [10.0, 1.0, 0.1, 0.01, 0.001] |
| simpleKT | outer fold 3 | weight decay: 2 | [0.1, 0.01, 0.001] | [10.0, 1.0, 0.1, 0.01, 0.001] |
| simpleKT | outer fold 4 | weight decay: 2, width: 1 | [0.1, 0.01, 0.001]; [8, 16, 32] | [10.0, 1.0, 0.1, 0.01, 0.001]; [8, 16, 32, 64] |
| simpleKT | outer fold 5 | weight decay: 2 | [0.1, 0.01, 0.001] | [10.0, 1.0, 0.1, 0.01, 0.001] |
| AKT | outer fold 1 | weight decay: 2 | [0.1, 0.01, 0.001] | [10.0, 1.0, 0.1, 0.01, 0.001] |
| AKT | outer fold 2 | width: 1 | [8, 16, 32] | [8, 16, 32, 64] |
| AKT | outer fold 3 | weight decay: 2 | [0.1, 0.01, 0.001] | [10.0, 1.0, 0.1, 0.01, 0.001] |
| AKT | outer fold 5 | width: 1, weight decay: 2 | [8, 16, 32]; [0.1, 0.01, 0.001] | [8, 16, 32, 64]; [10.0, 1.0, 0.1, 0.01, 0.001] |
| EERNN | outer fold 1 | width: 1, weight decay: 2 | [8, 16, 32]; [0.1, 0.01, 0.001] | [4, 8, 16, 32]; [10.0, 1.0, 0.1, 0.01, 0.001] |
| EERNN | outer fold 2 | weight decay: 1 | [0.1, 0.01, 0.001] | [1.0, 0.1, 0.01, 0.001] |
| EERNN | outer fold 3 | weight decay: 1 | [0.1, 0.01, 0.001] | [1.0, 0.1, 0.01, 0.001] |
| EERNN | outer fold 4 | weight decay: 2, width: 1 | [0.1, 0.01, 0.001]; [8, 16, 32] | [10.0, 1.0, 0.1, 0.01, 0.001]; [4, 8, 16, 32] |
| EERNN | outer fold 5 | width: 1 | [8, 16, 32] | [8, 16, 32, 64] |
| EKT | outer fold 1 | weight decay: 2, width: 1 | [0.1, 0.01, 0.001]; [8, 16, 32] | [10.0, 1.0, 0.1, 0.01, 0.001]; [4, 8, 16, 32] |
| EKT | outer fold 2 | weight decay: 2, width: 1 | [0.1, 0.01, 0.001]; [8, 16, 32] | [10.0, 1.0, 0.1, 0.01, 0.001]; [8, 16, 32, 64] |
| EKT | outer fold 3 | weight decay: 2, width: 1 | [0.1, 0.01, 0.001]; [8, 16, 32] | [10.0, 1.0, 0.1, 0.01, 0.001]; [4, 8, 16, 32] |
| EKT | outer fold 4 | weight decay: 1 | [0.1, 0.01, 0.001] | [1.0, 0.1, 0.01, 0.001] |
| EKT | outer fold 5 | width: 1, weight decay: 2 | [8, 16, 32]; [0.1, 0.01, 0.001] | [4, 8, 16, 32]; [10.0, 1.0, 0.1, 0.01, 0.001] |

**Settings still at an edge of their final grid** (widening stopped at its limit of 3 steps or at the lowest possible count)

| Family | Outer fold | Chosen | Lowest inner loss at |
| --- | --- | --- | --- |
| Matrix factorization | outer fold 1 | factors 1 | factors 2 |
| Matrix factorization | outer fold 2 | factors 1 | factors 2 |
| Matrix factorization | outer fold 3 | factors 1 | factors 2 |
| Matrix factorization | outer fold 4 | factors 1 | factors 4 |
| Matrix factorization | outer fold 5 | factors 1 | factors 2 |
| Hierarchical | outer fold 2 | tau item 0.297, text components 256 | tau item 0.667, text components 256 |
| Boosted trees | outer fold 1 | leaves 2 | leaves 2 |
| Boosted trees | outer fold 2 | leaves 2 | leaves 2 |
| Boosted trees | outer fold 3 | leaves 2 | leaves 2 |
| Boosted trees | outer fold 4 | leaves 2 | leaves 8 |
| Boosted trees | outer fold 5 | leaves 2 | leaves 2 |
| SAKT | outer fold 4 | epochs 1 | epochs 1 |
| simpleKT | outer fold 4 | epochs 1 | epochs 2 |
| AKT | outer fold 2 | epochs 1 | epochs 1 |
| AKT | outer fold 3 | epochs 1 | epochs 3 |
