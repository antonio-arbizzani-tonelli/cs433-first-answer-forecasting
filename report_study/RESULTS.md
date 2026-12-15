# Results of the report study

Each script of [`report_study/`](./) writes its results to a folder of the same name in [`results/report_study/`](../results/report_study/), with a JSON file of every number. Each step below gives the question, the findings and what they imply. What each step does: [README](README.md). Rules and reasons: the [protocol](../docs/PROTOCOL.md) (steps 1 to 4, shared by both studies) and the [protocol of the report study](../docs/REPORT_STUDY_PROTOCOL.md) (steps 5 to 8).

| Step | Protocol section | Results |
| --- | --- | --- |
| 1. Build the dataset | [2](../docs/PROTOCOL.md#2-data) | [`step_01_build_dataset/`](../results/report_study/step_01_build_dataset/) |
| 2. Explore the data | — | [`step_02_explore_data/`](../results/report_study/step_02_explore_data/) |
| 3. Very basic baselines | [3](../docs/PROTOCOL.md#3-scores), [5](../docs/PROTOCOL.md#5-very-basic-baselines) | [`step_03_very_basic_baselines/`](../results/report_study/step_03_very_basic_baselines/) |
| 4. Feature study | [4](../docs/PROTOCOL.md#4-candidate-inputs), [6](../docs/PROTOCOL.md#6-feature-study-development-folds-logistic-regression) | [`step_04_feature_study/`](../results/report_study/step_04_feature_study/) |
| 5. Tune the reference and main models | [3](../docs/REPORT_STUDY_PROTOCOL.md#3-models), [4](../docs/REPORT_STUDY_PROTOCOL.md#4-the-same-care-for-each-main-model), [5](../docs/REPORT_STUDY_PROTOCOL.md#5-the-main-models-in-detail) | [`step_05_tune_models/`](../results/report_study/step_05_tune_models/); the language model's runs: [`large_language_model/`](../results/report_study/large_language_model/) |
| 6. Compare on development | [6](../docs/REPORT_STUDY_PROTOCOL.md#6-comparison-on-development) | [`step_06_compare_on_development/`](../results/report_study/step_06_compare_on_development/) |
| 7. Diagnostics | [7](../docs/REPORT_STUDY_PROTOCOL.md#7-diagnostics-on-development), [9](../docs/REPORT_STUDY_PROTOCOL.md#9-ethical-risk) | [`step_07_diagnostics/`](../results/report_study/step_07_diagnostics/) |
| 8. Score the test | [8](../docs/REPORT_STUDY_PROTOCOL.md#8-test) | [`step_08_score_the_test/`](../results/report_study/step_08_score_the_test/) |

**Reading the numbers** ([protocol, section 3](../docs/PROTOCOL.md#3-scores)).

- *Log loss* is the score that chooses. Lower is better. Always forecasting 50% gives 0.693.
- It is given on three *panels*, the sets of answers scored, pooled over the 5 outer folds: new wording (the main question), near matches, and all activities (the use question).
- A *difference* is first minus second, paired by answer. Below 0, the first is better. It comes with a 95% learner-bootstrap interval.
- *Folds* counts the outer folds, out of 5, where the first is lower.
- A difference is *clear* when its interval excludes 0. For primary comparisons (steps 6 and 8), the Holm-adjusted p must also be below 0.05.
- Steps 3 to 5 are uncorrected for their many comparisons. There, one interval barely excluding 0 is weak evidence.
- In figures, green is lower, red higher, grey not distinguishable from 0.

## Step 1. Build the dataset

**Question.** Which rows, groups and folds does every later step read?

![From the delivery to the table, and the two groups](../results/report_study/step_01_build_dataset/dataset_overview.png)

*(a) How the delivered activities become graded first attempts; (b, c) how alike the two groups are.*

- **Grading loses almost nothing.** The table holds 8,196 graded first attempts from 714 learners, out of 29,220 delivered activities. Set aside ([Data, section 2](../docs/DATA.md#2-from-the-delivery-to-8196-rows)):
  - 18,286 screens that are not graded exercises (text, video, role-play, other);
  - 1,344 decision-tree exercises without a right answer;
  - 1,345 never answered or only skipped;
  - only 49 that cannot be graded or shown reliably.
- **Development has five folds of learners; the test is a separate group of learners** ([Data, section 3](../docs/DATA.md#3-groups-and-folds)).
  - Development: 571 learners and 6,725 activities. Each fold has 114 or 115 learners (1,203 to 1,473 activities).
  - Test: 143 learners and 1,471 activities.
- **Both groups have nearly the same mix, so a test score speaks for the same kind of learners.**
  - Activities per learner: about 15% have one activity, 26% 2–4, 20% 5–10, 40% 11 or more.
  - Research participants are 23% of development and 21% of the test. Public accounts are 46% and 48%.
- **Most wording is new, so the main question is the common case.** New wording is 72% to 85% of scored activities in every split, and 77% in the test.

## Step 2. Explore the data

**Question.** What does the development data look like, and what does that imply for the baselines, the inputs and the scores?

Development rows only. Fields: [`variable_catalogue.md`](../results/report_study/step_02_explore_data/variable_catalogue.md). Shares of full credit come with 95% learner-bootstrap intervals.

![Development data at a glance](../results/report_study/step_02_explore_data/data_overview.png)

*Full credit by format (a), by earlier answers (b), by learner (c) and by panel, new wording or near match (d).*

- **About half of first answers earn full credit, and the format moves this most.** 52% of first answers earn full credit: 75% in multiple choice, 34% in categorization. Hence the format-rate baseline. The format also serves as skill ([protocol, section 7](../docs/PROTOCOL.md#7-candidate-models)):
  - AFM and PFA use the format as skill, because more than half of the lessons have a single learner.
  - BKT chooses its skill among one for all, the lesson and the format. It takes the format in every fold.
- **A history mainly tells the learner's level.** Full credit rises from 45% on a first answer to 59% after 50 or more earlier answers. Yet the 71 learners with 20 or more activities do not improve over their first 20 answers: 56% on the first, 48% to 55% after. The rise comes from the stronger learners staying longer. Slow learning beyond 20 answers is not excluded.
- **Learners differ more than chance, so the history is an input (block H).** Take the 339 learners with 5 or more activities. The standard deviation of their share of full credit is 0.20, against 0.14 under format chance alone.
- **New wording earns full credit more often than near matches.** It reaches 51% to 58%, against 40% to 46%, in every fold. Near matches are almost all (98% to 100%) an exercise shown word for word to a learner of another fold. The data do not tell why, so the two are always scored apart.

![How the development data are spread](../results/report_study/step_02_explore_data/distributions.png)

*How activities spread over learners (a, c) and exercise texts (b), and how long the texts are (d).*

- **Most exercise texts are shown once, hence the new-wording question.** 81% of activities have a text unique in development. 16% have a text shown 20 times or more. A per-exercise parameter has nothing to learn from on most rows. Rasch is not expected to help there.
- **Activity is unequal, and histories are short.**
  - The median learner has 7 activities. The most active 10% give 42% of them, hence a per-learner diagnostic score.
  - A quarter of answers follow at most 3 earlier answers. The median is 9.
  - The median exercise has 54 words.

![Full credit by group, and partial credit by format](../results/report_study/step_02_explore_data/full_credit_by_group.png)

*Full credit by account class (a) and language (b); partial credit by format (c).*

- **Account classes differ.** Research participants earn full credit on 45% (41% to 48%), organization accounts on 57% (53% to 60%). Account class is a group of step 7's ethical check, not an input ([protocol, section 11](../docs/PROTOCOL.md#11-ethical-risk)). Languages do not differ clearly: English 52%, Spanish 56% (44% to 68%).
- **"Not full credit" differs by format.** In categorization, 64% of first answers have some parts right and 2% none. Multiple choice and open answers have a single part. The target stays full credit ([Data, section 2](../docs/DATA.md#2-from-the-delivery-to-8196-rows)).

![Full credit by exercise kind and by text within each format](../results/report_study/step_02_explore_data/exercise_kinds_and_text.png)

*Full credit by exercise kind (a), and by thirds of text length (b) and option similarity (c) within each format ([how exercises are described](../docs/REPORT_STUDY_PROTOCOL.md#reading-the-results-by-exercise)).*

- **The kind of task matters.** Full credit is 75% when choosing one answer, 47% when answering several parts and 50% when writing it. Steps 4 to 7 read results by these kinds.
- **The text matters a little, mostly through length.** Longer is harder in three formats, where length also counts blanks or items:
  - fill in the blank: 52% in the shortest third, 38% in the longest;
  - matching: 69% to 59%;
  - categorization: 44% in the shortest third, 26% and 31% in the others.

  Elsewhere there is no clear difference. Similar options do not make multiple choice harder (77%, 72%, 78%). Step 4 tests whether the text adds anything beyond block S, which already measures length.

![How new the wording is](../results/report_study/step_02_explore_data/new_wording_similarity.png)

- **New wording and near matches separate sharply, so no result hinges on the threshold.** A scored text's highest similarity to one the forecast could have seen has median 0.48. Near matches sit at 1, with almost nothing between. New wording is 80% to 81% of answers at any threshold from 0.80 to 0.99 (81% at the protocol's 0.93).

## Step 3. Very basic baselines

**Question.** How good is a forecast that knows almost nothing, and which such forecast must every model beat?

Definitions: [protocol, section 5](../docs/PROTOCOL.md#5-very-basic-baselines). Full tables (AUC, RMSE, accuracy): [`baseline_tables.md`](../results/report_study/step_03_very_basic_baselines/baseline_tables.md); calibration and per-learner log loss: [`baseline_scores.json`](../results/report_study/step_03_very_basic_baselines/baseline_scores.json).

![Very basic baselines](../results/report_study/step_03_very_basic_baselines/baseline_scores.png)

| Baseline | New wording (5,430 answers) | Near matches (1,295) | All activities (6,725) |
| --- | ---: | ---: | ---: |
| Base rate | 0.691 | 0.701 | 0.693 |
| Format rate | 0.673 (−0.018; −0.026, −0.011) | 0.599 | 0.658 (−0.034; −0.042, −0.027) |
| Learner rate | 0.684 (−0.007; −0.024, 0.007) | 0.681 | 0.684 (−0.009; −0.024, 0.003) |
| Exercise rate | 0.691 (0.000) | 0.487 | 0.652 (−0.041; −0.052, −0.031) |

*Log loss; in brackets, the difference from the base rate and its 95% interval.*

- **The format rate is the baseline to beat.** It is chosen in all 5 outer folds. Hereafter it is "the very basic baseline". It is the reference of step 5's differences and of the primary comparisons (steps 6 and 8). It is also the first current choice of the [rule](../docs/PROTOCOL.md#8-choosing-one-model).
- **The learner's own rate helps only with a history.** Its interval includes zero on all three panels. With 1 or 2 earlier answers it is worse than the base rate (0.707 against 0.693). With 10 or more it is better (0.669 against 0.692). Step 5 finds the same for the tuned models.
- **The exercise rate is useless exactly where the project looks.**
  - On new wording, no fitting learner saw the exercise, so it falls back to the base rate.
  - On near matches, it is by far the best.
  - On all activities, it is not distinguishable from the format rate (−0.007, −0.016 to 0.003).

  A model memorizing exercises would look good on all activities, yet say nothing about a new one. Hence new wording chooses.
- **Near matches come from few learners**: 130 of the 571. They are noisier than their 1,295 answers suggest.

## Step 4. Feature study

**Question.** Which kinds of input carry the signal on new wording, and which repeat each other?

One logistic regression is fitted on sets of the blocks of [protocol section 4](../docs/PROTOCOL.md#4-candidate-inputs): **H** history, **S** structure, **T** text, **R** other learners, **L** lessons. It runs at the logistic family's starting settings (C = 0.1; E5, three fields, 8 components each; 20 neighbours, weight power 4). It only describes: no input or setting is chosen from it. The ladder depends on block order; leaving one out does not. So the two are read together. Two input definitions were set after a review of this study ([Changes](../docs/CHANGES.md#inputs-and-report-of-step-4-after-its-review)), so its outer scores are slightly optimistic. All comparisons, also by format and exercise kind: [`feature_study_tables.md`](../results/report_study/step_04_feature_study/feature_study_tables.md).

![Each block added and left out](../results/report_study/step_04_feature_study/feature_ladder.png)

*Top: the ladder; bottom: each block added last to the other four.*

| Comparison | New wording | Folds | Near matches | All activities | Folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| *Added in order* | | | | | |
| H (vs base rate) | −0.023 (−0.037, −0.012) | 5 | −0.057 (−0.074, −0.040) | −0.030 (−0.042, −0.019) | 5 |
| H+S (vs H) | −0.015 (−0.022, −0.008) | 5 | −0.103 (−0.119, −0.088) | −0.032 (−0.040, −0.025) | 5 |
| H+S+T (vs H+S) | 0.000 (−0.003, 0.004) | 2 | −0.040 (−0.050, −0.030) | −0.007 (−0.011, −0.003) | 4 |
| H+S+T+R (vs H+S+T) | −0.004 (−0.007, −0.001) | 4 | −0.028 (−0.037, −0.019) | −0.008 (−0.012, −0.005) | 5 |
| H+S+T+R+L (vs H+S+T+R) | 0.003 (0.001, 0.006) | 0 | 0.000 (−0.002, 0.003) | 0.003 (0.001, 0.005) | 0 |
| *Left out of H+S+T+R+L (vs H+S+T+R+L)* | | | | | |
| without H | 0.021 (0.009, 0.035) | 0 | 0.024 (0.010, 0.041) | 0.022 (0.011, 0.034) | 0 |
| without S | 0.003 (−0.001, 0.007) | 0 | 0.000 (−0.004, 0.004) | 0.002 (−0.001, 0.006) | 0 |
| without T | 0.000 (−0.003, 0.002) | 3 | 0.002 (−0.003, 0.006) | 0.000 (−0.002, 0.002) | 2 |
| without R | 0.004 (0.001, 0.007) | 1 | 0.028 (0.019, 0.037) | 0.009 (0.005, 0.012) | 0 |
| without L | −0.003 (−0.006, −0.001) | 5 | 0.000 (−0.003, 0.002) | −0.003 (−0.005, −0.001) | 5 |

- **History and structure carry the signal on new wording.** H+S is already 0.021 below step 3's format rate (−0.034 to −0.010, all 5 folds). Left out, history costs most. Added last, structure gains little, as the other blocks overlap it.
- **The text adds nothing detectable on new wording.** It adds nothing after H+S, nothing after S alone (+0.001), nothing when left out, and nothing in any format or exercise kind. Alone, it is 0.012 below the base rate: what it knows, the structure knows. On near matches it helps until other learners are in, by recognizing an exercise already seen. So:
  - as these encoders represent it, a new exercise's text says nothing beyond its format, length and release fields;
  - the language model must show a gain from the text, which its shuffled-text control tests (step 7);
  - the input sets are nested: each adds one block to the previous one, so no set has R without T. Choosing H+S+T+R in step 5 is therefore no evidence that the text helps. Step 7 refits without T.
- **Other learners help a little, through similar stems, not only identical ones.** R also helps on the 5,019 new-wording answers whose stem no fitting answer has (−0.004). It helps most on written answers (−0.005, −0.009 to −0.001, all 5 folds). On near matches, R alone is the strongest block (−0.207).
- **Lessons make the forecast slightly worse, with any penalty.** L mostly repeats H: the lesson content seen goes with the number of earlier answers (ρ = 0.91). No stronger penalty removes its cost. That suggests that lesson habits differ between fitting and scored learners. This says nothing about whether lessons help learners.
- **Other versions of a block change little** ([figure](../results/report_study/step_04_feature_study/feature_alternatives.png)). The four text encoders (E5, TF-IDF, Azure, frozen Qwen) and three field choices are within 0.002 of E5 with three fields. Only the extended history (21 features) is lower on new wording (−0.004, −0.007 to −0.001, 4 folds of 5). Its calibration error is higher (0.035 against 0.023).
- **A penalty chosen on the inner splits is stronger but keeps the picture** ([figure](../results/report_study/step_04_feature_study/feature_ladder_chosen_penalty.png)).
  - C is 0.003 or 0.01 for every set and fold, never at an edge.
  - The full set goes from 0.652 to 0.649.
  - The ladder keeps its shape: H −0.024, S −0.017, T 0.000, R −0.003, L +0.002.

  The fixed C = 0.1 is too weak. Step 5 chooses C = 0.01.

![The strongest feature of each block](../results/report_study/step_04_feature_study/strongest_features.png)

*Full credit by decile of the strongest feature of each block.*

- **The strongest features move full credit a lot.**
  - The other learners' share on similar stems: from 17% in the lowest decile to 74% in the highest.
  - The learner's earlier share in the same format: from 29% to 75%. With no earlier answer in the format, full credit is 50%. So a history speaks only for learners who have one.
  - Exercises showing options: 60%, others 49%.
  - The strongest lesson feature: only 46% to 57%.
- **Many inputs repeat each other** ([correlations](../results/report_study/step_04_feature_study/feature_correlations.png), [associations](../results/report_study/step_04_feature_study/associations.png)).
  - In H, success rates overall, on the last five answers and in the same lesson correlate 0.80 to 0.86.
  - In S, presence of options and of a context nearly fix each other (ρ = −0.995).
  - The strongest single association, the log number of possible answers (ρ = −0.30), mostly separates formats.

  Under a strong penalty, repetition costs little. That is one reason the complete study's flexible families end close to the logistic family ([its step 5](../other_studies/complete_study/RESULTS.md#step-5-tune-the-model-families)).

## Step 5. Tune the reference and main models

**Question.** How good is each model on learners it never saw, when every model is tuned the same way?

- *Differences*: model minus the very basic baseline of the same fold (the format rate in all 5).
- *Settings per fold*: mean settings evaluated per outer fold.
- *Inner log loss*: the chosen settings on their inner splits.
- *DKT, three seeds*: the chosen setting fitted with three seeds (inner loss averaged). *DKT, one seed* is shown for comparison.

Per-fold settings and every model by history: [`models_tables.md`](../results/report_study/step_05_tune_models/models_tables.md).

![Each model against the very basic baseline](../results/report_study/step_05_tune_models/models_against_baseline.png)

| Model | Settings per fold | Inner log loss, new wording | Log loss, new wording | Difference, new wording | Folds | Log loss, all | Difference, all | Calibration error, new wording |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Very basic baseline | 4 | 0.673 | 0.673 |  |  | 0.658 |  | 0.038 |
| BKT | 3 | 0.667 | 0.666 | −0.006 (−0.016, 0.002) | 4 | 0.649 | −0.010 (−0.018, −0.003) | 0.023 |
| Rasch | 6 | 0.678 | 0.679 | 0.007 (−0.011, 0.021) | 1 | 0.651 | −0.008 (−0.023, 0.004) | 0.019 |
| AFM | 6 | 0.658 | 0.659 | −0.014 (−0.031, −0.002) | 5 | 0.641 | −0.018 (−0.032, −0.007) | 0.037 |
| PFA | 6 | 0.664 | 0.664 | −0.009 (−0.020, −0.001) | 5 | 0.648 | −0.010 (−0.020, −0.003) | 0.028 |
| Logistic | 140 | 0.648 | 0.651 | −0.021 (−0.035, −0.010) | 5 | 0.622 | −0.036 (−0.049, −0.025) | 0.022 |
| DKT, three seeds |  | 0.656 | 0.656 | −0.016 (−0.027, −0.008) | 5 | 0.639 | −0.020 (−0.029, −0.012) | 0.018 |
| Language model | 4 | 0.652 | 0.645 | −0.027 (−0.042, −0.015) | 5 | 0.616 | −0.042 (−0.055, −0.031) | 0.021 |
| DKT, one seed | 204 | 0.656 | 0.662 | −0.011 (−0.023, −0.001) | 5 | 0.643 | −0.015 (−0.026, −0.006) | 0.037 |

**Difference from the very basic baseline on new wording, by the learner's number of earlier answers** (first row: the baseline's log loss)

| Model | 0–2 (1,185 answers) | 3–9 (1,554) | 10–49 (2,072) | 50+ (619) |
| --- | ---: | ---: | ---: | ---: |
| Very basic baseline | 0.675 | 0.672 | 0.673 | 0.666 |
| AFM | 0.002 (−0.007, 0.011) | −0.005 (−0.018, 0.006) | −0.020 (−0.041, −0.001) | −0.045 (−0.120, 0.003) |
| Logistic | 0.003 (−0.010, 0.016) | −0.017 (−0.031, −0.003) | −0.029 (−0.049, −0.012) | −0.055 (−0.113, −0.012) |
| DKT, three seeds | −0.002 (−0.008, 0.004) | −0.014 (−0.022, −0.005) | −0.022 (−0.037, −0.008) | −0.034 (−0.075, −0.004) |
| Language model | −0.003 (−0.016, 0.010) | −0.024 (−0.038, −0.009) | −0.035 (−0.057, −0.015) | −0.056 (−0.117, −0.006) |

![Tuning curves](../results/report_study/step_05_tune_models/tuning_curves.png)

*Inner log loss on new wording along each model's main setting (C, or DKT's epochs), minus the fold's lowest; a circle marks the value chosen.*

- **All three main models are clearly below the format rate on new wording.** This holds in all 5 folds. Their point estimates are lower than every literature baseline's. The language model has the lowest log loss of all. Knowing the format took 0.018 off the base rate; the main models take about as much again. Tests against AFM and between the main models: step 6. Tuned logistic regression ends about where H+S did at step 4's fixed settings: its search buys little beyond history and structure.
- **Choosing on new wording costs nothing on all activities.** Gains there are larger. The three models meet the use question's constraint.
- **The literature baselines rank as their ideas predict.** AFM and PFA, which count practice per skill, are below the format rate in all 5 folds. BKT is close to it. Rasch is the only model above it on new wording. Yet Rasch is the lowest of the four on near matches (0.530, against 0.565 for AFM): a per-exercise difficulty does not exist for a new exercise.
- **Logistic regression: a strong penalty and the other learners, never the lessons.**
  - C = 0.01 in all 5 folds, with a clear minimum in every tuning curve.
  - The inputs are H+S+T+R in 4 folds and H+S+T in fold 4.
  - Encoder and fields vary across folds (Azure, TF-IDF, E5; stem or three fields), as step 4 suggests.
  - R prefers few, close neighbours: 5 to 20, weight power 6.
- **DKT: a strong penalty and no exercise features.** Weight decay is 1.0 in all 5 folds, with its range widened twice above the grid, up to 10. DKT thus reads only formats and outcomes. It tests the sequence idea without the text (its no-text check in step 7 has nothing to remove). Its curve along the epochs is nearly flat.
- **The language model takes the longest prompt and the higher learning rate in every fold**, the corner of its grid.
  - A 2,048-token prompt lowers the inner loss by 0.004 to 0.008 against 512 tokens.
  - A learning rate of 2·10⁻⁴ lowers it by 0.003 to 0.006 against 10⁻⁴.

  The grid is not widened ([protocol](../docs/REPORT_STUDY_PROTOCOL.md#5-the-main-models-in-detail)), so more of either might help. Its score is a lower bound for this recipe.
- **Averaging three seeds pays.** DKT's new-wording log loss falls from 0.662 to 0.656, and its calibration error halves. The language model, being costly, is tuned with one seed. Step 7 adds a second.
- **Choice optimism grows with the settings tried.** With 3 to 6 settings, inner and outer losses nearly match. Logistic regression (about 140 per fold) goes from 0.648 to 0.651. Single-seed DKT (about 200) goes from 0.656 to 0.662. Hence all comparisons use outer scores.
- **The language model may gain most from more data.** It is the only main model whose outer loss is below its inner one. Outer fits learn from 4 folds, inner fits from 3. For the language model, the extra fold is worth more than its choice among 4 settings costs. On inner forecasts it is above logistic regression; on outer ones, below. Its second seed, though, is 0.007 worse on the outer folds (step 7), erasing the gain. The evidence is within seed noise.
- **The gain comes from learners with a history.** On a learner's first three answers (22% of new-wording answers), no model is clearly below the format rate. The gain grows with history, with wide intervals after 50 or more. So:
  - for the tutor, a new learner's forecast is no better than the format rate, whatever the model;
  - for the ethical risk, learners with little history are the most exposed. Step 7 checks calibration by earlier answers and tries indicators of 0, 1 and 2 earlier answers;
  - for the language model, whose 512-token prompt shows little of a long history, more helps. It chooses 2,048 tokens in every fold, and its gain after 50 or more earlier answers (0.056) matches logistic regression's.

## Step 6. Compare on development

**Question.** Which differences between the main models and the very basic baseline, and between the main models, are clear after the Holm adjustment? Which model does the rule recommend?

Tables: [`comparison_tables.md`](../results/report_study/step_06_compare_on_development/comparison_tables.md); every number: [`comparison.json`](../results/report_study/step_06_compare_on_development/comparison.json).

![The 12 primary comparisons](../results/report_study/step_06_compare_on_development/primary_comparisons.png)

**The 12 primary comparisons** (first minus second model; 95% learner-bootstrap interval; folds where the first is lower; p Holm-adjusted over the 12)

| Comparison | New wording | Folds | p | All activities | Folds | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic − format rate | −0.021 (−0.035, −0.010) | 5 | < 0.01 | −0.036 (−0.049, −0.025) | 5 | < 0.01 |
| DKT − format rate | −0.016 (−0.027, −0.008) | 5 | < 0.01 | −0.020 (−0.029, −0.012) | 5 | < 0.01 |
| Language model − format rate | −0.027 (−0.042, −0.015) | 5 | < 0.01 | −0.042 (−0.055, −0.031) | 5 | < 0.01 |
| Logistic − DKT | −0.005 (−0.011, 0.001) | 3 | 0.183 | −0.017 (−0.023, −0.010) | 5 | < 0.01 |
| Logistic − language model | 0.006 (−0.001, 0.013) | 2 | 0.183 | 0.006 (0.000, 0.012) | 2 | 0.183 |
| DKT − language model | 0.011 (0.004, 0.019) | 1 | 0.015 | 0.022 (0.015, 0.029) | 0 | < 0.01 |

DKT is DKT with three seeds. The format rate is the very basic baseline, chosen in every fold.

- **Each main model is clearly below the format rate** on both questions, in all 5 folds.
- **The language model is clearly below DKT** on both questions. On new wording it is lower in 4 of 5 folds. Reading exercise and history as words does better than a sequence model of formats and outcomes.
- **The language model and logistic regression are not clearly apart.** The language model is lower on both questions in 3 of 5 folds, but the new-wording interval includes 0. Logistic regression is clearly below DKT on all activities, not on new wording.
- **Against AFM** (secondary), on new wording:
  - the language model is clearly lower (−0.014, −0.022 to −0.006);
  - logistic regression is clearly lower, but barely (−0.008, −0.015 to −0.0005);
  - DKT is not clearly lower.
- **By exercise kind** (secondary), **the gains lie in several-part exercises and written answers.** On choosing one answer, the format rate is already low (0.566). There no main model is clearly below it.

**The recommended model is logistic regression** (the [rule](../docs/PROTOCOL.md#8-choosing-one-model) takes models in order of complexity).

- **Nested folds: the rule chooses logistic regression on each outer fold's inner forecasts.** There, the language model's inner log loss is above logistic regression's in 4 of 5 folds (differences from −0.003 to +0.011 on new wording). It never passes the rule. The nested score of the procedure is thus logistic regression's: 0.651 on new wording, 0.622 on all activities.
- **Final tuning (the 5 outer splits) also keeps logistic regression.**
  - AFM replaces the format rate.
  - Logistic regression replaces AFM (−0.010 on new wording, −0.017 to −0.002).
  - The language model is 0.002 lower (−0.009 to 0.005), an interval that includes zero. It is 0.002 higher on all activities, above the tolerance of 0.001. So it does not replace logistic regression.

  Without margins the rule makes the same choice. Logistic regression is chosen here among about 140 settings, the language model among 4. This flatters logistic regression more: in step 5, its outer loss is 0.004 above its inner one, the language model's 0.007 below.
- **So the language model's lower outer score does not make it the recommendation.** The rule chooses on inner forecasts, where it is not ahead. With one seed, its outer advantage is within the noise of 571 learners. Over two seeds (secondary, not adjusted for multiple comparisons) it is clear, but only 0.007 (step 7). Its cost is a further, practical reason: four 40 GB GPUs for about two and a half hours per fit at 2,048 tokens, against seconds on a laptop.
- **Outlook: the language model is worth revisiting as data grow.** Logistic regression still improves with more learners, but slowly (step 7). The language model may gain more from more data, though within seed noise. Step 8 scores both again, fitted on all development learners.

**Final settings**, chosen again on the 5 outer splits ([`final_tuning/`](../results/report_study/step_06_compare_on_development/final_tuning/)) and fitted by step 8 on all development learners:

| Model | Final setting |
| --- | --- |
| Very basic baseline | Format rate |
| BKT | Skill: format |
| Rasch | C = 0.1 |
| AFM | C = 1.0 |
| PFA | C = 0.1 |
| Logistic | H+S+T+R; E5, three fields, 4 components per field; 20 neighbours, weight power 4; C = 0.01 |
| DKT | Width 16, weight decay 1.0, 2 epochs, no exercise features |
| Language model | 2,048-token prompt, learning rate 2·10⁻⁴ |

## Step 7. Diagnostics

**Question.** Does each main model over- or underfit? Is it calibrated, on all learners and within each group? Where are its errors? Does it use the text? How much does the language model's seed move it?

Tables: [`diagnostics_tables.md`](../results/report_study/step_07_diagnostics/diagnostics_tables.md); every number: [`diagnostics.json`](../results/report_study/step_07_diagnostics/diagnostics.json).

**Overfitting** (log loss; own fitting rows: the outer fits scored on the rows they were fitted on)

| Model | Inner, new wording | Outer, new wording | Own fitting rows, all (mean of folds) | Outer, all (mean of folds) |
| --- | ---: | ---: | ---: | ---: |
| Logistic | 0.648 | 0.651 | 0.609 | 0.621 |
| DKT, three seeds | 0.656 | 0.656 | 0.635 | 0.639 |
| Language model | 0.652 | 0.645 | 0.586 | 0.617 |

![Learning curves](../results/report_study/step_07_diagnostics/learning_curves.png)

*Logistic regression and DKT refitted on 25%, 50%, 75% and 100% of their fitting learners; the language model is not refitted, as each fit takes hours on four GPUs.*

- **No main model overfits much.** Own fitting rows beat outer folds by 0.012 for logistic regression, 0.004 for DKT and 0.031 for the language model. The language model fits its own rows most closely, as a many-parameter model trained for one epoch does. Yet it has the lowest outer loss.
- **Logistic regression still improves with more learners, but slowly. DKT does not improve steadily.**
  - Logistic regression on new wording: 0.659 with a quarter of its fitting learners, 0.654 with half, 0.652 with all.
  - DKT's one-seed curve is flat after half, within seed noise. Its point at 100% is a refit with its first seed only. So it differs slightly (0.663 on new wording) from step 5 (0.662 with one seed, 0.656 with three).
  - The language model's gain from 3 to 4 folds (step 5) suggests it would gain more.

![Calibration](../results/report_study/step_07_diagnostics/calibration.png)

*Share with full credit against the mean forecast, by bin of forecasts, on the 5 outer folds.*

- **All three are well calibrated on average.** In step 5 their errors are 0.018 to 0.022 on new wording, against 0.038 for the format rate. Forecasts are rarely below 0.1 or above 0.9, so none is confident enough to be very wrong often.
- **The gains come from many visibly different forecasts.** On new wording, logistic regression moves 42% of forecasts by more than 0.1 from the format rate's; the language model moves 44%, DKT 22%. Yet the 10th to 90th percentiles stay about 0.35 to 0.75 for every model, like the format rate. The models re-rank answers rather than becoming more extreme.
- **Errors by format and kind: the models gain on every format but one.** On multiple choice (75% full credit), no model beats the format rate's 0.561 by more than 0.007. The most confident errors are mostly multiple-choice or matching exercises, forecast at about 0.79 to 0.92 and answered wrong. The models learn that these formats usually succeed, and cannot see a slip.

![Calibration by group](../results/report_study/step_07_diagnostics/group_calibration.png)

**Ethical risk: calibration by group** (all activities; mean forecast minus share with full credit, 95% interval)

| Group | Learners | Answers | Logistic | DKT, three seeds | Language model |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–2 earlier answers | 571 | 1,478 | −0.003 (−0.028, 0.021) | 0.003 (−0.023, 0.029) | 0.003 (−0.022, 0.028) |
| 50+ earlier answers | 19 | 619 | −0.010 (−0.065, 0.053) | −0.040 (−0.107, 0.024) | −0.016 (−0.069, 0.038) |
| Organization accounts | 163 | 1,898 | −0.017 (−0.038, 0.006) | −0.040 (−0.065, −0.012) | −0.009 (−0.031, 0.015) |
| Research participants | 131 | 1,807 | 0.004 (−0.022, 0.027) | 0.052 (0.026, 0.078) | 0.006 (−0.018, 0.030) |
| Sequencing | 214 | 376 | 0.011 (−0.039, 0.062) | 0.020 (−0.033, 0.076) | 0.063 (0.013, 0.115) |
| Learners with a single answer | 85 | 85 | 0.161 (0.065, 0.259) | 0.169 (0.074, 0.264) | 0.121 (0.021, 0.218) |

- **Logistic regression, the recommended model, is calibrated in every group** of at least 100 answers. No interval excludes 0, except a slight underestimate on matching (−0.029, −0.058 to −0.001).
- **DKT is miscalibrated by account class.** It overestimates research participants and underestimates organization accounts (and multiple choice, by 0.033). Reading only formats and outcomes, it cannot tell the classes apart, whose success rates differ (45% against 57%). The other models read block S or the prompt, which carry the difference.
- **The language model overestimates sequencing.** This is its only clear miscalibration among groups of at least 100 answers known in advance.
- **Every model overestimates learners with a single answer**, by 0.12 to 0.17. These learners earn full credit on 33% of these answers. The group is known only afterwards: a learner is in it because they stopped, and a first failure may be why. So the tutor cannot single them out when forecasting.
- **Learners with little history are calibrated but not helped.** On their first three answers, every model is calibrated (within 0.003 on average) but no better than the format rate (step 5). Their risk is not a biased forecast. It is a forecast right on average but uninformative for the individual.

**Mitigations for the recommended model** (variant minus logistic regression on the 5 outer folds; above 0: the variant is worse)

| Variant | New wording | All activities | Taken by the rule |
| --- | ---: | ---: | ---: |
| Recalibration by history group | 0.001 (−0.001, 0.002) | 0.000 (−0.001, 0.002) | 0 of 5 folds |
| Recalibration by account class | 0.000 (−0.001, 0.002) | 0.000 (−0.001, 0.002) | 0 of 5 folds |
| Indicators of 0, 1 and 2 earlier answers | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) | 0 of 5 folds |

- **Neither mitigation (two recalibrations, one set of indicators) changes anything, and the rule takes none.** Logistic regression is already calibrated in these groups. The indicators add nothing beyond block H's log number of earlier answers. The remaining risk for new learners is too little information, not a correctable bias: only more of their own answers can help them.

**Use of the text** (variant minus model, on the 5 outer folds; above 0: the variant is worse)

| Model | Variant | New wording | All activities |
| --- | --- | ---: | ---: |
| Logistic | without block T | −0.002 (−0.004, 0.000) | −0.001 (−0.003, 0.000) |
| Logistic | texts shuffled among exercises | 0.005 (0.000, 0.009) | 0.004 (0.000, 0.008) |
| Language model | texts shuffled among exercises | 0.030 (0.022, 0.038) | 0.046 (0.038, 0.054) |
| Language model | zero-shot (no fine-tuning) | 0.537 (0.485, 0.589) | 0.605 (0.553, 0.659) |

- **Block T does not help logistic regression.** It stays because input sets are nested and T precedes R, the block that helps (step 4). Logistic regression still reads the text through R's neighbours and S's text measures. Shuffling texts among exercises changes all three. It costs 0.005 on new wording, in all 5 folds. The complete study finds 0.010 for its own logistic regression, at its own settings. So logistic regression's use of the text is small but real. DKT has no exercise features, so no text to remove.
- **The language model does use the text.** In this control, each exercise's text is replaced by another's, for training and scoring (same replacement everywhere, format tag kept). The model is then 0.030 worse on new wording, in all 5 folds, and 0.112 worse on near matches. The shuffled text also misstates length, options and kind of task, which logistic regression reads in block S. So the control shows use of the text as written, not of meaning beyond the structure.
- **Fine-tuning is essential.** Without it, the log loss is 0.537 higher on new wording (0.485 to 0.589), far above the base rate's.

**Seed of the language model** (on the 5 outer folds, at the setting chosen in each fold; first seed: the fits of steps 5 and 6; two seeds: the average of their logits)

| Difference | New wording | All activities |
| --- | ---: | ---: |
| Second seed − first seed | 0.007 (0.002, 0.012) | 0.005 (0.001, 0.010) |
| Two seeds − first seed | −0.001 (−0.003, 0.002) | −0.002 (−0.004, 0.000) |
| Logistic − second seed | −0.001 (−0.008, 0.005) | 0.001 (−0.005, 0.006) |
| Logistic − two seeds | 0.007 (0.001, 0.013) | 0.008 (0.002, 0.013) |

- **The seed moves the language model about as much as it moves a sequence model** (up to 0.007; DKT 0.005). The second seed is 0.007 worse on new wording, lower in only 1 of 5 folds. The first seed was a favourable draw. Its gap to logistic regression (0.006, step 6) is no larger than the seed's effect. With the second seed alone, the two are level.
- **Averaged over two seeds, as DKT is over three, the language model is below logistic regression.** On new wording the interval is 0.001 to 0.013, and it is lower in only 3 of 5 folds. This secondary result is not adjusted for multiple comparisons. It does not change the recommendation (step 6). It implies two things:
  - the uneven seed count was part of why the language model did not clearly beat logistic regression;
  - with the same care as DKT, it is the most accurate forecast on development, at a far higher cost. On the test it is not (step 8).

## Step 8. Score the test

**Question.** How good are the models on learners that no choice has seen?

Every model is fitted on all 571 development learners at its final setting (step 6). It then forecasts the 143 test learners: 1,471 answers, 1,140 on new wording ([`test_tables.md`](../results/report_study/step_08_score_the_test/test_tables.md), [`test_scores.json`](../results/report_study/step_08_score_the_test/test_scores.json)). Forecasts were saved with their SHA-256 ([`test_forecasts_sha256.json`](../results/report_study/step_08_score_the_test/test_forecasts_sha256.json)) before any score was computed.

**Primary comparisons on the test** (first minus second, log loss, 95% learner-bootstrap interval; p: Holm-adjusted over the 12 comparisons)

| Comparison | New wording | p | All activities | p |
| --- | ---: | ---: | ---: | ---: |
| Logistic − format rate | −0.022 (−0.036, −0.006) | 0.048 | −0.046 (−0.065, −0.029) | < 0.01 |
| DKT, three seeds − format rate | −0.008 (−0.019, 0.003) | 0.475 | −0.013 (−0.023, −0.004) | 0.045 |
| Language model − format rate | −0.013 (−0.029, 0.003) | 0.475 | −0.035 (−0.053, −0.018) | < 0.01 |
| Logistic − DKT, three seeds | −0.014 (−0.025, −0.003) | 0.109 | −0.033 (−0.047, −0.020) | < 0.01 |
| Logistic − language model | −0.009 (−0.021, 0.003) | 0.475 | −0.011 (−0.023, 0.001) | 0.333 |
| DKT, three seeds − language model | 0.005 (−0.010, 0.019) | 0.538 | 0.022 (0.007, 0.037) | 0.048 |

| Model | Log loss, new wording | Log loss, all | AUC, new wording |
| --- | ---: | ---: | ---: |
| Base rate | 0.691 | 0.694 | 0.500 |
| Format rate | 0.660 | 0.649 | 0.612 |
| BKT | 0.649 | 0.633 | 0.655 |
| Rasch | 0.685 | 0.653 | 0.568 |
| AFM | 0.659 | 0.638 | 0.649 |
| PFA | 0.651 | 0.636 | 0.652 |
| Logistic | 0.639 | 0.603 | 0.680 |
| DKT, three seeds | 0.652 | 0.636 | 0.650 |
| Language model (first seed) | 0.648 | 0.614 | 0.667 |
| Language model, second seed | 0.642 | 0.608 | 0.679 |
| Language model, two seeds | 0.641 | 0.607 | 0.680 |

- **Logistic regression is the only main model clearly below the format rate on new wording.** It is 0.022 below, as on development (0.021). Its Holm p is 0.048 among the report study's 12 primary comparisons, and 0.018 in the complete study among its 6. DKT and the language model are clearly below the format rate only on all activities.
- **On new wording, no two main models clearly differ after Holm** (logistic regression − DKT: Holm p = 0.11). Logistic regression has the lowest log loss. On all activities, logistic regression and the language model are both clearly below DKT.
- **Against AFM** (secondary; best literature baseline on development), **only logistic regression is clearly lower** (−0.020, −0.032 to −0.009). The language model (−0.011) and DKT (−0.006) are not.
  - On the test, BKT and PFA are lower than AFM. Logistic regression is not clearly below BKT: BKT is 0.011 higher (−0.003 to 0.023).
  - This study compares its main models only with AFM, the best literature baseline on development, chosen before the test. The difference from BKT comes from the complete study, which compares every family with the same logistic regression.
- **The gain again comes from learners with a history.**
  - After 0 to 2 earlier answers, no model is clearly below the format rate (logistic regression −0.008, −0.032 to 0.016).
  - After 10 to 49, logistic regression is 0.029 below it, the language model 0.031.
  - Only 2 test learners (14 answers) have 50 or more earlier answers.
- **The seed (secondary) moves the language model as much as on development, but the other way.**
  - The second seed is 0.006 below the first (−0.016 to 0.005).
  - The two-seed average is 0.007 below the first (−0.012 to −0.001).
  - Logistic regression is 0.002 below the average (−0.013 to 0.008).
- **Calibration by group** (logistic regression, all activities): **calibrated in every group of at least 100 answers but three.** The exceptions are open answers (+0.071, 0.023 to 0.114), fill in the blank (−0.064) and learners with 2 to 4 answers in all (+0.068).
  - Research participants are calibrated (+0.016). DKT again overestimates them (+0.084).
  - The language model's first seed forecasts too low in several groups: organization accounts −0.056, learners with 11 or more answers −0.034. Its calibration error on new wording is 0.042, the second seed's 0.015.

**Implication.** The test confirms step 6's recommendation. Logistic regression keeps its gain over the format rate on new learners, at the same size, and no model is clearly better. The language model's development lead (0.006) is not found on the test: there it is 0.009 the other way, not clear either. This is consistent with both being within the noise of the learner sample and of the seed. On a learner's first three answers, the format rate is still as good as any model.
