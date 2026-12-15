**Nested choice: the family the rule chose in each outer fold**

| Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
| --- | --- | --- | --- | --- |
| Logistic | Logistic | Average of two | Logistic | Logistic |

Outer log loss of the procedure: 0.652 on new wording, 0.623 on all activities.

**Every family against the procedure on the 5 outer folds** (difference: family minus procedure, paired by answer, with a 95% learner-bootstrap interval; p: Holm-adjusted over all families and both panels; chosen: in how many outer folds the rule chose the family)

| Family | Chosen | Difference, new wording | p | Difference, all | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Very basic baseline | 0 | 0.021 (0.009, 0.035) | 0.004 | 0.036 (0.025, 0.049) | 0.004 |
| BKT | 0 | 0.015 (0.008, 0.021) | 0.004 | 0.026 (0.019, 0.033) | 0.004 |
| Rasch | 0 | 0.027 (0.019, 0.035) | 0.004 | 0.028 (0.020, 0.035) | 0.004 |
| AFM | 0 | 0.007 (0.000, 0.014) | 0.419 | 0.018 (0.011, 0.026) | 0.004 |
| PFA | 0 | 0.012 (0.006, 0.019) | 0.004 | 0.026 (0.019, 0.033) | 0.004 |
| Logistic | 4 | 0.000 (−0.001, 0.000) | 1.000 | 0.000 (−0.001, 0.000) | 1.000 |
| Matrix factorization | 0 | 0.025 (0.016, 0.033) | 0.004 | 0.017 (0.010, 0.025) | 0.004 |
| Hierarchical | 0 | 0.011 (0.005, 0.017) | 0.007 | 0.004 (−0.001, 0.010) | 1.000 |
| Boosted trees | 0 | 0.002 (−0.002, 0.006) | 1.000 | 0.003 (−0.001, 0.007) | 1.000 |
| MLP | 0 | 0.000 (−0.002, 0.001) | 1.000 | −0.001 (−0.002, 0.001) | 1.000 |
| DKT | 0 | 0.010 (0.003, 0.016) | 0.038 | 0.021 (0.014, 0.027) | 0.004 |
| SAKT | 0 | 0.017 (0.008, 0.025) | 0.004 | 0.028 (0.020, 0.035) | 0.004 |
| simpleKT | 0 | 0.014 (0.007, 0.020) | 0.004 | 0.019 (0.013, 0.026) | 0.004 |
| AKT | 0 | 0.019 (0.010, 0.029) | 0.004 | 0.024 (0.016, 0.034) | 0.004 |
| EERNN | 0 | 0.013 (0.007, 0.018) | 0.004 | 0.015 (0.010, 0.021) | 0.004 |
| EKT | 0 | 0.018 (0.010, 0.029) | 0.004 | 0.023 (0.015, 0.033) | 0.004 |
| SmolLM2-360M | 0 | 0.030 (0.021, 0.038) | 0.004 | 0.039 (0.031, 0.047) | 0.004 |
| Qwen2.5-0.5B | 0 | 0.015 (0.005, 0.025) | 0.038 | 0.012 (0.002, 0.022) | 0.197 |
| Llama 3.2 1B | 0 | 0.015 (0.007, 0.022) | 0.006 | 0.016 (0.008, 0.023) | 0.004 |
| Average of two | 1 | 0.000 (−0.001, 0.000) | 1.000 | 0.000 (−0.001, 0.000) | 1.000 |

**Final procedure: the rule on the 5 development folds** (each family minus the current choice; it replaces it when lower on new wording by at least 0.002 with an interval below 0 and not higher on all activities by more than 0.001)

| Family | Current choice | Difference, new wording | Difference, all | Replaces |
| --- | --- | ---: | ---: | --- |
| BKT | Very basic baseline | −0.006 (−0.016, 0.002) | −0.010 (−0.018, −0.003) | no |
| Rasch | Very basic baseline | 0.005 (−0.010, 0.018) | −0.006 (−0.018, 0.005) | no |
| AFM | Very basic baseline | −0.016 (−0.035, −0.002) | −0.022 (−0.038, −0.009) | yes |
| PFA | AFM | 0.006 (−0.002, 0.015) | 0.011 (0.003, 0.019) | no |
| Logistic | AFM | −0.010 (−0.017, −0.002) | −0.022 (−0.029, −0.014) | yes |
| Matrix factorization | Logistic | 0.028 (0.018, 0.036) | 0.022 (0.014, 0.030) | no |
| Hierarchical | Logistic | 0.007 (0.001, 0.013) | 0.003 (−0.002, 0.008) | no |
| Boosted trees | Logistic | 0.001 (−0.003, 0.005) | 0.000 (−0.003, 0.003) | no |
| MLP | Logistic | −0.001 (−0.002, 0.000) | −0.001 (−0.002, 0.000) | no |
| DKT | Logistic | 0.011 (0.004, 0.018) | 0.027 (0.020, 0.034) | no |
| SAKT | Logistic | 0.015 (0.006, 0.023) | 0.030 (0.023, 0.038) | no |
| simpleKT | Logistic | 0.013 (0.006, 0.021) | 0.026 (0.019, 0.034) | no |
| AKT | Logistic | 0.017 (0.009, 0.024) | 0.017 (0.010, 0.023) | no |
| EERNN | Logistic | 0.009 (0.003, 0.014) | 0.014 (0.009, 0.019) | no |
| EKT | Logistic | 0.012 (0.006, 0.019) | 0.023 (0.017, 0.029) | no |
| SmolLM2-360M | Logistic | 0.034 (0.025, 0.043) | 0.047 (0.039, 0.055) | no |
| Qwen2.5-0.5B | Logistic | 0.020 (0.009, 0.030) | 0.020 (0.010, 0.030) | no |
| Llama 3.2 1B | Logistic | 0.019 (0.011, 0.026) | 0.024 (0.017, 0.031) | no |
| Average of two | Logistic | −0.001 (−0.001, 0.000) | −0.001 (−0.001, 0.000) | no |

**Final model:** Logistic, setting {"input_set": "H+S+T+R", "text_encoder": "e5", "text_fields": "three_fields", "components_per_field": 4, "neighbours_k": 20, "neighbour_weight_power": 4, "C": 0.01}.

**Best other family** (compared with the final model on the test, protocol section 9): MLP.

**Sensitivity** (protocol section 8; only reported: the choice stays that of the rule). The rule without its margins chooses Average of two. The families by their outer log loss on new wording in step 5: Logistic 0.651, MLP 0.651, Average of two 0.652, Boosted trees 0.654, AFM 0.659, DKT 0.662, Hierarchical 0.663, PFA 0.664, EERNN 0.665, simpleKT 0.665, BKT 0.666, Llama 3.2 1B 0.666, Qwen2.5-0.5B 0.667, SAKT 0.669, EKT 0.670, AKT 0.671, Very basic baseline 0.673, Matrix factorization 0.677, Rasch 0.679, SmolLM2-360M 0.681.
