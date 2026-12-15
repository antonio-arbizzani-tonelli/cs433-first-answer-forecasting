**Final model: Logistic**, at its final setting of step 6, on the 5 outer folds.

**Validation curves of the logistic family** (log loss, mean of the 5 outer folds; *: final setting)

| Setting | Value | Own fitting rows | Outer, new wording | Outer, all |
| --- | ---: | ---: | ---: | ---: |
| C | 0.0001 | 0.664 | 0.675 | 0.665 |
| C | 0.0003 | 0.641 | 0.663 | 0.643 |
| C | 0.001 | 0.621 | 0.653 | 0.624 |
| C | 0.003 | 0.611 | 0.649 | 0.616 |
| C | 0.01 * | 0.607 | 0.648 | 0.614 |
| C | 0.03 | 0.605 | 0.648 | 0.614 |
| C | 0.1 | 0.604 | 0.649 | 0.615 |
| C | 0.3 | 0.603 | 0.650 | 0.615 |
| C | 1.0 | 0.603 | 0.650 | 0.616 |
| C | 3.0 | 0.603 | 0.651 | 0.617 |
| C | 10.0 | 0.603 | 0.651 | 0.617 |
| components_per_field | 2 | 0.608 | 0.649 | 0.615 |
| components_per_field | 4 * | 0.607 | 0.648 | 0.614 |
| components_per_field | 8 | 0.605 | 0.647 | 0.614 |
| components_per_field | 16 | 0.602 | 0.648 | 0.614 |
| components_per_field | 32 | 0.597 | 0.652 | 0.616 |

**Learning curves of the final model** (log loss, mean of the folds and draws)

| Share of fitting learners | Own fitting rows | Outer, new wording | Outer, all |
| ---: | ---: | ---: | ---: |
| 0.25 | 0.607 | 0.656 | 0.628 |
| 0.5 | 0.607 | 0.652 | 0.619 |
| 0.75 | 0.606 | 0.649 | 0.616 |
| 1.0 | 0.607 | 0.648 | 0.614 |

**By earlier answers, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Earlier answers | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, Very basic baseline | Calibration, Very basic baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0-2 | 571 | 1,478 | 0.49 | 0.650 | −0.004 (−0.029, 0.020) | 0.675 | 0.031 (0.003, 0.059) |
| 3-9 | 377 | 2,113 | 0.52 | 0.599 | 0.001 (−0.020, 0.022) | 0.641 | 0.007 (−0.020, 0.034) |
| 10-49 | 226 | 2,515 | 0.52 | 0.608 | 0.001 (−0.022, 0.024) | 0.662 | −0.004 (−0.038, 0.030) |
| 50+ | 19 | 619 | 0.59 | 0.609 | −0.008 (−0.066, 0.057) | 0.666 | −0.087 (−0.181, 0.005) |

**By account class, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Account class | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, Very basic baseline | Calibration, Very basic baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| education account | 15 | 81 | 0.56 | 0.680 | 0.066 (−0.017, 0.206) | 0.668 | −0.014 (−0.084, 0.204) |
| organisation account | 163 | 1,898 | 0.57 | 0.647 | −0.017 (−0.039, 0.006) | 0.669 | −0.056 (−0.087, −0.017) |
| public | 262 | 2,939 | 0.53 | 0.648 | 0.006 (−0.018, 0.030) | 0.673 | −0.023 (−0.062, 0.014) |
| research participant | 131 | 1,807 | 0.45 | 0.524 | 0.002 (−0.024, 0.025) | 0.623 | 0.094 (0.059, 0.128) |

**By format, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Format | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, Very basic baseline | Calibration, Very basic baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| categorization | 357 | 1,254 | 0.34 | 0.562 | 0.020 (−0.007, 0.047) | 0.643 | 0.000 (−0.038, 0.037) |
| fill in the blank | 355 | 1,014 | 0.46 | 0.656 | 0.002 (−0.031, 0.036) | 0.691 | 0.000 (−0.041, 0.040) |
| matching | 381 | 1,005 | 0.65 | 0.588 | −0.024 (−0.052, 0.003) | 0.651 | −0.001 (−0.035, 0.033) |
| multiple choice | 330 | 963 | 0.75 | 0.539 | −0.010 (−0.036, 0.016) | 0.558 | 0.000 (−0.030, 0.030) |
| open answer | 453 | 2,113 | 0.50 | 0.663 | 0.001 (−0.021, 0.025) | 0.695 | −0.001 (−0.035, 0.035) |
| sequencing | 214 | 376 | 0.45 | 0.668 | −0.003 (−0.051, 0.048) | 0.695 | 0.001 (−0.059, 0.061) |

**By language, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Language | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, Very basic baseline | Calibration, Very basic baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| missing | 15 | 110 | 0.53 | 0.744 | −0.067 (−0.191, 0.147) | 0.655 | −0.042 (−0.130, 0.104) |
| de | 1 | 2 | 0.00 | 0.485 | 0.384 (0.384, 0.384) | 0.853 | 0.563 (0.563, 0.563) |
| en | 543 | 6,340 | 0.52 | 0.613 | 0.001 (−0.013, 0.015) | 0.657 | 0.000 (−0.023, 0.023) |
| es | 21 | 273 | 0.56 | 0.604 | −0.015 (−0.090, 0.061) | 0.682 | 0.003 (−0.105, 0.122) |

**By learner activity, all activities** (log loss; calibration: mean forecast minus share with full credit, 95% interval; above 0: forecasts too high, below 0: too low)

| Learner activity | Learners | Answers | Share | Log loss, Logistic | Calibration, Logistic | Log loss, Very basic baseline | Calibration, Very basic baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 85 | 85 | 0.33 | 0.681 | 0.175 (0.078, 0.270) | 0.707 | 0.205 (0.111, 0.300) |
| 2-4 | 147 | 414 | 0.47 | 0.666 | 0.026 (−0.020, 0.070) | 0.677 | 0.046 (−0.005, 0.096) |
| 5-10 | 113 | 829 | 0.54 | 0.668 | −0.014 (−0.044, 0.015) | 0.678 | −0.020 (−0.057, 0.017) |
| 11+ | 226 | 5,397 | 0.53 | 0.601 | −0.004 (−0.020, 0.013) | 0.653 | −0.004 (−0.033, 0.023) |

**Mitigations for Logistic** (protocol section 11; variant minus model on the 5 outer folds, above 0: the variant is worse; replaces: in how many outer folds the rule, with margin 0.002 and tolerance 0.001, takes the variant on the inner forecasts)

| Variant | New wording | All activities | Replaces |
| --- | ---: | ---: | ---: |
| recalibration by history group | 0.001 (−0.001, 0.002) | 0.000 (−0.001, 0.002) | 0 of 5 |
| recalibration by account class | 0.000 (−0.002, 0.002) | −0.001 (−0.002, 0.001) | 0 of 5 |
| indicators of 0 1 2 earlier answers | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) | 0 of 5 |

**The improvement of protocol section 10 for Logistic** (docs/CHANGES.md: the weight of each history summary may differ by exercise format; variant minus model on the 5 outer folds, above 0: the variant is worse; replaces: in how many outer folds the rule, with margin 0.002 and tolerance 0.001, takes the variant on the inner forecasts)

| Variant | New wording | All activities | Replaces |
| --- | ---: | ---: | ---: |
| format by history interactions | 0.000 (−0.002, 0.002) | 0.000 (−0.001, 0.002) | 0 of 5 |

**Variants of the final model against it** (variant minus final model, log loss, paired by answer, 95% interval; above 0: the variant is worse). A topic is held out from the fitting learners and scored on the outer fold; the 4 topic categories with the most answers are held out, the next has 176 answers.

| Variant | Answers | New wording | All activities |
| --- | ---: | ---: | ---: |
| texts shuffled among exercises | 6,725 | 0.010 (0.005, 0.014) | 0.009 (0.004, 0.013) |
| fitted without the topic Agentic AI | 1,867 | 0.004 (−0.001, 0.010) | 0.004 (−0.002, 0.010) |
| fitted without the topic Study | 1,785 | 0.002 (−0.009, 0.011) | 0.091 (0.075, 0.105) |
| fitted without the topic Generative AI | 1,738 | 0.009 (0.004, 0.014) | 0.009 (0.004, 0.014) |
| fitted without the topic Responsible AI | 398 | 0.002 (−0.004, 0.006) | 0.002 (−0.004, 0.006) |

**What the final model uses** (logistic regression fitted on all development learners: absolute coefficients on standardized inputs, summed by block, and their mean per input). A block with more inputs collects a larger sum, so the shares are not a ranking of the blocks; the paired differences of the feature study (step 4) are.

| Block | Inputs | Weight | Share | Mean per input |
| --- | ---: | ---: | ---: | ---: |
| history | 8 | 0.665 | 21% | 0.083 |
| structure | 47 | 1.499 | 47% | 0.032 |
| text | 12 | 0.531 | 17% | 0.044 |
| other learners | 2 | 0.480 | 15% | 0.240 |

**Learners who started late** (fitted on the learners who started before the percentile of start dates; final model minus very basic baseline)

| Percentile | Learners fitted | Learners scored | Final model, new wording | Final model, all | Difference, new wording | Difference, all |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 60 | 343 | 228 | 0.640 | 0.640 | −0.031 (−0.060, −0.008) | −0.031 (−0.060, −0.008) |
| 70 | 400 | 171 | 0.641 | 0.641 | −0.034 (−0.065, −0.008) | −0.034 (−0.065, −0.008) |
| 80 | 457 | 114 | 0.633 | 0.633 | −0.039 (−0.079, −0.005) | −0.038 (−0.078, −0.004) |

**Stability** (10 repetitions of 5-fold learner splits, every family tuned locally at its final setting; the language models are left out)

| Repetition | Chosen | Average of two | Final model, new wording | Final model, all |
| ---: | --- | --- | ---: | ---: |
| 1 | Logistic | MLP + Logistic | 0.645 | 0.614 |
| 2 | Logistic | Boosted trees + MLP | 0.645 | 0.613 |
| 3 | Average of two | Boosted trees + Logistic | 0.645 | 0.612 |
| 4 | Average of two | Boosted trees + Logistic | 0.647 | 0.614 |
| 5 | Logistic | Logistic + MLP | 0.644 | 0.612 |
| 6 | Logistic | MLP + Logistic | 0.644 | 0.612 |
| 7 | Logistic | MLP + Logistic | 0.646 | 0.615 |
| 8 | Average of two | Boosted trees + MLP | 0.645 | 0.613 |
| 9 | Average of two | MLP + Boosted trees | 0.646 | 0.613 |
| 10 | Average of two | Boosted trees + MLP | 0.647 | 0.615 |

The rule chooses the final model in 5 of 10 repetitions.

**Robustness of the choice.** With the Brier score in place of the log loss, the rule (margin 0.002, tolerance 0.001: the numbers of the log loss, stricter on the Brier scale, whose differences are smaller) chooses Logistic; without margins, Logistic.

**Most confident errors of the final model on new wording** (the answers with the highest log loss)

| Format | Kind | Earlier answers | Forecast | Full credit |
| --- | --- | ---: | ---: | ---: |
| multiple choice | choose one answer | 26 | 0.894 | 0 |
| multiple choice | choose one answer | 62 | 0.889 | 0 |
| multiple choice | choose one answer | 19 | 0.888 | 0 |
| matching | several parts | 26 | 0.886 | 0 |
| multiple choice | choose one answer | 28 | 0.883 | 0 |
| multiple choice | choose one answer | 10 | 0.883 | 0 |
| multiple choice | choose one answer | 13 | 0.870 | 0 |
| matching | several parts | 1 | 0.863 | 0 |
| multiple choice | choose one answer | 14 | 0.861 | 0 |
| matching | several parts | 16 | 0.859 | 0 |
| multiple choice | choose one answer | 25 | 0.857 | 0 |
| matching | several parts | 4 | 0.854 | 0 |
| multiple choice | choose one answer | 7 | 0.853 | 0 |
| matching | several parts | 8 | 0.850 | 0 |
| multiple choice | choose one answer | 17 | 0.848 | 0 |
