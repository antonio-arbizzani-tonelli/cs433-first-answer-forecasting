# Results of the complete study

The complete study compares 20 model families under the [protocol](../../docs/PROTOCOL.md) and chooses one with a rule fixed in advance. This page gives the steps it adds; steps 1 to 4 are shared with the report study ([report_study/RESULTS.md](../../report_study/RESULTS.md)).

| Step | Question | Protocol | Results |
| --- | --- | --- | --- |
| 5. Tune the model families | How good is each family, tuned on the inner splits? | [7](../../docs/PROTOCOL.md#7-candidate-models) | [`step_05_tune_model_families/`](../../results/other_studies/complete_study/step_05_tune_model_families/) |
| 6. Choose one model | Which family wins under the rule? | [8](../../docs/PROTOCOL.md#8-choosing-one-model) | [`step_06_choose_one_model/`](../../results/other_studies/complete_study/step_06_choose_one_model/) |
| 7. Checks on development | Fit, errors, calibration by group, use of the text, stability? | [10](../../docs/PROTOCOL.md#10-checks-on-development-secondary), [11](../../docs/PROTOCOL.md#11-ethical-risk) | [`step_07_checks_on_development/`](../../results/other_studies/complete_study/step_07_checks_on_development/) |
| 8. Score the test | How good is the final model on unseen learners? | [9](../../docs/PROTOCOL.md#9-test) | [`step_08_score_the_test/`](../../results/other_studies/complete_study/step_08_score_the_test/) |

Scores are given on three panels ([protocol section 2](../../docs/PROTOCOL.md#2-data), [Data, section 5](../../docs/DATA.md#5-new-wording)): *new wording*, which chooses; *near matches*; and *all activities*. The *very basic baseline* is the best of four simple rates, chosen in each outer fold: the format rate in all 5 folds.

## Step 5. Tune the model families

Each family chooses its setting on the inner splits of each outer fold (lowest pooled log loss on new wording) and is scored on that outer fold ([protocol section 7](../../docs/PROTOCOL.md#7-candidate-models)); the three language models are not tuned, each running one fixed recipe on all 25 splits ([language models](language_models/README.md)).

In the table:
- *difference*: the family minus the very basic baseline, paired by answer, with a 95% learner-bootstrap interval (below 0 is better);
- *folds*: the outer folds in which the family is lower than the baseline;
- *outer minus inner*: how much choosing flattered the inner score.

With 19 families on three panels, one interval that just excludes 0 is weak evidence: read it with the folds. Other scores, chosen settings and every setting evaluated: [`model_families_tables.md`](../../results/other_studies/complete_study/step_05_tune_model_families/model_families_tables.md), [`search/`](../../results/other_studies/complete_study/step_05_tune_model_families/search/).

![Model families against the very basic baseline](../../results/other_studies/complete_study/step_05_tune_model_families/model_families.png)

**Scores on the 5 outer folds** (inner: chosen settings on their inner splits; AUC: mean over folds; settings: evaluated per outer fold, mean of 5)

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

### What the scores show

- **Four families lead, tied, well below the baseline on new wording:** logistic regression and the MLP 0.651 (−0.021, all 5 folds), the average of two 0.652, boosted trees 0.654. All keep history and structure in every fold, usually text and other learners too, and trade places fold by fold (boosted trees lowest in folds 2 and 5, 0.009 above logistic regression in folds 1 and 3). A flexible model adds nothing a penalized linear model on the same inputs misses.
- **Models built around the exercise do well only on near matches:** on new wording matrix factorization and Rasch are not below the baseline (+0.004, +0.007); on near matches matrix factorization (0.485) is second only to the hierarchical model (0.477). Their exercise terms need answers to the same exercise.
- **Sequence models add little:** −0.011 to −0.002, every interval including 0 except DKT's; with short histories (median 7 activities) there is little sequence to learn. simpleKT and AKT were retuned after a [coding error](../../docs/CHANGES.md#a-coding-error-in-simplekt-and-akt-found-after-step-5). Classic knowledge tracing is in between: AFM −0.014, PFA −0.009 (both all 5 folds), BKT −0.006.
- **The small language models, untuned at 512 tokens, do no better than the simple families:** Qwen2.5-0.5B and Llama 3.2 1B −0.006 (intervals include 0), SmolLM2-360M +0.009, so 0.015 to 0.030 above the logistic family. The forecast comes from the fine-tuning (untrained they score 1.02 to 1.21, worse than a constant 50%), and they use the text (shuffled texts cost 0.008 to 0.013). Their gain grows little with history (−0.012 and −0.019 after 50 answers, against −0.055 for logistic regression): at 512 tokens the median learner with 10 or more earlier answers shows only 4 of them ([`history_in_prompt.md`](../../results/other_studies/complete_study/step_05_tune_model_families/language_models/history_in_prompt.md)).
- **The gain comes from learners with a history:** on the 22% of new-wording answers after 0 to 2 earlier ones, no family beats the baseline (logistic +0.003); the gain grows to −0.017 after 3 to 9, −0.029 after 10 to 49, −0.055 after 50 or more. Per learner, logistic regression gains 0.014 (0.021 per answer). For a learner's first answers, the format rate is as good as any model here.

### Settings and selection optimism

![Tuning curves](../../results/other_studies/complete_study/step_05_tune_model_families/tuning_curves.png)

- **The data ask for strong penalties and small models:** in all 5 folds the MLP takes α = 100, the trees 2 leaves, matrix factorization 1 factor (partly by the tie rule), logistic regression C = 0.01 (loss rising on both sides). The sequence models take a weight decay of 1.0, ten times the protocol's strongest, in 23 of 30 choices, mostly with 1 to 3 epochs.
- **The more settings a family tries, the more its inner score flatters it** ([`selection_optimism.png`](../../results/other_studies/complete_study/step_05_tune_model_families/selection_optimism.png)): within 0.002 for 3 to 13 settings, 0.004 for the families with 140 to 491, 0.004 to 0.011 for the single-seed sequence models. The true optimism is somewhat larger, since outer fits use more learners, which alone lowers the outer loss (the untuned language models are 0.006 to 0.010 lower outside). Step 6's nested outer score corrects it; the margin does not.

### Secondary analyses and runs

These choose nothing ([`secondary_analyses_tables.md`](../../results/other_studies/complete_study/step_05_tune_model_families/secondary_analyses_tables.md), [`secondary_runs_tables.md`](../../results/other_studies/complete_study/step_05_tune_model_families/language_models/secondary_runs_tables.md)).

- **The seed matters only for the sequence models:** up to 0.007, as much as the gaps between them, so their order is not reliable (the MLP: at most 0.001).
- **The chosen text representation brings no gain:** logistic regression without block T is 0.002 lower (−0.004 to 0.000), the hierarchical model with the start representation 0.003 lower. All MLP and matrix factorization fits converge.
- **The language models' runs repeat:** two other seeds move them by at most 0.006.
- **A longer prompt helps only long histories:** at 2,048 tokens Llama 3.2 1B is 0.009 lower (−0.017 to 0.000), 0.024 after 50 or more answers, and no longer clearly above logistic regression (+0.006, −0.001 to 0.013); SmolLM2 0.007 lower. Qwen2.5-0.5B gains nothing from 1,024 to 8,192 tokens: it overfits (0.535 on its own rows against 0.635; gaps of 0.015 to 0.033 for the LoRA models). Shuffled texts still cost 0.014 at 4,096 tokens, and untrained losses stay above 1. A fit takes 1.8 to 3.5 minutes per outer split at 512 tokens, 8 to 16 at 2,048.

## Step 6. Choose one model

The rule ([protocol section 8](../../docs/PROTOCOL.md#8-choosing-one-model)) takes the families from the simplest; one replaces the current choice only if lower on new wording by at least 0.002 (95% interval below zero) and not higher on all activities by more than 0.001. It runs within each outer fold (*nested procedure*: an honest outer score for "tune, then choose") and on the 5 outer splits (*final procedure*: the model the test will score) ([`choice_tables.md`](../../results/other_studies/complete_study/step_06_choose_one_model/choice_tables.md)).

![The rule and the procedure](../../results/other_studies/complete_study/step_06_choose_one_model/choice.png)

- **The final model is logistic regression** on H+S+T+R (E5, three fields, 4 components, 20 neighbours, C = 0.01). It replaces AFM, which had replaced the baseline.
- **The procedure is stable:** logistic regression in 4 outer folds, the average of two in the fifth. Its outer log loss is 0.652 on new wording and 0.623 on all activities, 0.021 and 0.036 below the baseline (baseline minus procedure, Holm-adjusted over every family on both panels: p = 0.004 on each).
- **The best families are tied within 0.001:** logistic regression, the MLP (the best other family, compared on the test) and the average of two. Without the margins the average of two wins by 0.001 (reported only), below the margin fixed in advance.

## Step 7. Checks on development

The checks study the final model on the outer splits and choose nothing; a difference above 0 means the variant is worse ([`checks_tables.md`](../../results/other_studies/complete_study/step_07_checks_on_development/checks_tables.md)).

![Validation curves](../../results/other_studies/complete_study/step_07_checks_on_development/validation_curves.png)

- **Little overfitting:** the outer loss is flat from C = 0.003 to 0.1 (0.648 to 0.649), against 0.607 on the fitting rows; 32 text components improve the fit (0.597) but worsen the outer loss (0.652). More learners would help a little: 0.656 on 25% of them, 0.648 on all.
- **The text matters, though little:** shuffling it costs 0.010 (0.005 to 0.014). History and other learners weigh most per input.
- **Calibrated in almost every group** ([`group_calibration.png`](../../results/other_studies/complete_study/step_07_checks_on_development/group_calibration.png)): the exception, the 85 learners with a single answer (0.175 too high, the baseline 0.205), cannot be recognized when forecasting. Research participants (45% full credit) are calibrated (0.002, the baseline 0.094). No mitigation changes the loss by more than 0.001, and the rule takes none.
- **The most confident errors** are multiple choice and matching forecast at 0.85 to 0.89, 11 of the 15 from learners with 10 or more earlier answers. The [improvement derived from them](../../docs/CHANGES.md#the-improvement-of-protocol-section-10-before-it-ran) changes the loss by 0.000, and the rule takes it in no fold.
- **The choice splits between two equals:** on 10 new fold draws, logistic regression 5 times and the average of two 5 times, with the final model at 0.644 to 0.647; with the Brier score, logistic regression.
- **It holds on later learners and unseen topics:** 0.031 to 0.039 below the baseline on later learners; holding a large topic out costs 0.002 to 0.009 on new wording ("Study" costs 0.091 on all activities, since most of its answers repeat known wordings).

## Step 8. Score the test

Every family is fitted on all 571 development learners at its final setting and forecasts the 143 test learners; the small language models' test forecasts come from their GPU runs ([`test_tables.md`](../../results/other_studies/complete_study/step_08_score_the_test/test_tables.md), [`test_scores.json`](../../results/other_studies/complete_study/step_08_score_the_test/test_scores.json)).

| The final model, logistic regression, minus | New wording | p | All activities | p |
| --- | ---: | ---: | ---: | ---: |
| Base rate | −0.053 (−0.068, −0.036) | < 0.01 | −0.091 (−0.115, −0.068) | < 0.01 |
| Very basic baseline | −0.022 (−0.036, −0.006) | 0.018 | −0.046 (−0.065, −0.029) | < 0.01 |
| MLP | 0.001 (−0.002, 0.004) | 0.964 | 0.000 (−0.003, 0.002) | 0.964 |

- **The final model keeps its gain on new learners:** 0.022 below the very basic baseline on new wording (Holm p = 0.018, over this study's 6 test comparisons; over the report study's 12, the same difference has p = 0.048), as on development (0.021), and 0.046 on all activities.
- **The best families stay tied:** the MLP (0.637), boosted trees and the average of two (0.638) are within about 0.001 of logistic regression (0.639) in paired difference, none clearly.
- **No sequence or language model does better:** the sequence models are 0.009 to 0.022 above logistic regression on new wording, the small language models 0.012 (Qwen2.5-0.5B) to 0.040 (SmolLM2-360M).
- **Calibration by group** is that of the report study's logistic regression, the same model: calibrated in every group of at least 100 answers but open answers (+0.071), fill in the blank (−0.064) and learners with 2 to 4 answers (+0.068).
