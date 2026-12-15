# Protocol

Every choice of the analysis, fixed before it runs, with its reason; the code reads the grids and rules from [`analysis_settings.py`](../analysis_settings.py). Sections 1 to 7 apply to both studies; sections 8 to 11 describe the complete study, of which the report study keeps the rule of section 8, the single opening of the test (section 9) and the ethical criterion (section 11), replacing the rest with [its own protocol](REPORT_STUDY_PROTOCOL.md). Anything not written here is a secondary analysis, labelled as such; later changes, with their reasons, are in [Changes](CHANGES.md). Results: [report study](../report_study/RESULTS.md) (steps 1 to 4, shared) and [complete study](../other_studies/complete_study/RESULTS.md) (steps 5 and after). Terms: [Names](#names); works cited: [References](#references).

## 1. Question

Scholé's tutor shows a learner an exercise. **What is the probability that the learner's first answer earns full credit?** The first answer is what the tutor must forecast before showing the exercise; later attempts follow its feedback. The main interest is **new wording**: an exercise whose text is not almost identical to any exercise answered by the learners the model was fitted on or seen earlier by the same learner. The tutor writes a new exercise for most learners, so most answers are of this kind, and it is the hard case, where a model cannot rely on how others did on the same exercise.

## 2. Data

How rows, groups, folds and the new-wording mask are built, and why: [Data](DATA.md).

- **Rows:** a learner's first non-skipped answer to an exercise (an *activity*), graded full credit (1) or not (0): 8,196 rows from 714 learners. Partial credit is never a target; only the extended history reads it, for earlier answers.
- **What a forecast may see** is cut when the exercise is shown, when the tutor forecasts: the exercise as displayed and its release fields (format, language, lesson, topic, curriculum position, provenance); the learner's answers submitted before, with their grades, and lesson events before; other learners' answers in the fitting data. Never the current answer, its grade or timing, later retries, or a learner outside the fitting data.
- **Whole learners** make the groups and folds, since the tutor meets new learners and one learner's answers are not independent. 571 development learners (6,725 activities) make every choice; 143 test learners (1,471 activities) are scored once, at the end ([section 9](#9-test)).
- **Splits.** Development learners form 5 folds. A *split* fits on some folds (*fitting rows*) and scores another (*scored rows*): 5 outer splits fit on four folds and score the fifth; inside each, 4 inner splits fit on three and score the fourth, so each fitting learner of an outer split is scored once: 20 inner splits, 25 development splits in all (the test adds one, [section 9](#9-test)). Choices ([sections 7](#7-candidate-models) and [8](#8-choosing-one-model)) use the 20 inner splits; the outer splits give the error of the whole procedure, since a score on the answers that chose a setting is optimistic (Varma and Simon 2006; Cawley and Talbot 2010).
- **New wording**, per split: visible text with cosine similarity below 0.93 to every exercise of the fitting learners and of the learner's own history, since a model could recognize it from either; the others are *near matches*. For the test, all development learners are fitting learners. Text measure, and why the threshold barely matters: [Data, section 5](DATA.md#5-new-wording).

## 3. Scores

| Role | Score |
| --- | --- |
| **Chooses** | Log loss on **new wording** |
| **Constraint** | Log loss on all activities |
| **Reported in every main table** | AUC, RMSE, accuracy at 0.5, on new wording and all activities |
| **Diagnostics** | Ten-bin calibration error and decile plot; per-learner average; near-match panel |
| **Robustness** | The choice of [section 8](#8-choosing-one-model) repeated with the Brier score |

The tutor uses the probability itself, to offer help or choose a difficulty, so the score must reward honest probabilities, as log loss, a proper scoring rule, does. AUC only measures whether successes rank above failures, so it never chooses; the Brier score, also proper but milder on confident errors, checks that the choice does not hinge on log loss (Pelánek 2015; Gneiting and Raftery 2007). New wording is the *main question*; all activities, the *use question*, is a constraint, because the tutor forecasts every exercise: a model chosen for new wording must not do worse on the whole.

- **Panels:** new wording, near matches (where a model can use answers to the same exercise), all activities. Probabilities are clipped to [10⁻⁷, 1 − 10⁻⁷], so that one certain error cannot make the log loss infinite.
- **Over the 5 outer folds**, scores pool the answers; the AUC is the mean of the folds' AUCs, since pooling forecasts from different fits would reward differences between folds.
- **Differences** are paired (first minus second), with 95% intervals from 2,000 learner-bootstrap draws (seed 2027): learners are resampled because one learner's answers go together; forecasts are held fixed, so the intervals cover the sampling of learners, not refitting.

## 4. Candidate inputs

Five blocks, each answering one question (code in [`forecasting/features/`](../forecasting/features/); alternatives compared in [section 6](#6-feature-study-development-folds-logistic-regression)):

- **H, history** (how has this learner done so far?): 8 summaries, the log count and the smoothed success rate (toward one half) over all earlier answers, the last five, the same format and the same lesson. *Extended history* (21 features) adds streaks, recency, trend, partial credit, timing, variety and results on similar earlier exercises.
- **S, structure** (what kind of exercise is it?): the 13 release fields of [Data, section 6](DATA.md#6-the-prepared-tables) and 7 simple quantities (log characters and words, share of digits, context and options present, log numbers of options and blanks). *Extended structure* (18 quantities) adds field lengths, parts and choices, option overlaps, and negation and explanation words.
- **T, text** (what does it ask?): the displayed exercise ([vectors](DATA.md#7-text-vectors)), by an encoder ranging from word counts to a language model, to see whether a richer reading helps (TF-IDF on word 1–2-grams with truncated SVD; E5; Azure `text-embedding-3-small`, OpenAI 2024; frozen Qwen2.5-0.5B, Qwen Team 2024); fields: whole exercise, stem, or stem, context and options; principal components per field. Per split, dimensions are standardized, then reduced: a few hundred are too many for 6,725 answers, and unstandardized, a few very large Qwen dimensions would take all the components. Options: the mean of the option vectors rescaled to unit length, so that many options do not give a longer vector (TF-IDF joins them). Categorization, sequencing and matching enter as whole exercise only; a missing field is zero after scaling.
- **R, other learners** (how did others do on similar exercises?): the share of full credit among the k fitting answers of other learners with the most similar stems, weights max(0, cos)^p, smoothed toward the base rate with prior weight 3; and log(1 + Σw), the evidence behind it. Stems are E5 vectors centred on their fitting-row mean, since uncentred any two stems have a cosine near 0.8 and the weights barely differ. Alternatives: *same-wording prior*, the exercise rate of [section 5](#5-very-basic-baselines); *level-matched*, weights also times exp(−½ (Δlevel / 0.15)²), level being (successes + 1) / (answers + 2) before the answer.
- **L, lessons** (what has the learner seen?): 13 features of the lesson screens played before, such as screens of each kind, time since the last one, screens of the same lesson, and word overlap of the exercise with the text screens seen.

Every transformation (imputation with missing-value indicators, scaling, one-hot encoding, TF-IDF vocabulary, principal components, neighbour statistics) is fitted on each split's fitting rows only; values seen fewer than 10 times share one column. Inputs built from other learners' answers (R, its alternatives, the exercise rate) leave out the row's own learner on fitting rows; otherwise a fitting row would find its own answer among its neighbours, and the model would over-trust R on scored learners.

**Input sets**, simplest first, each adding one block to the previous one, so that no set holds R without T: H; H+S; H+S+T; H+S+T+R; H+S+T+R+L. Families that read features choose the set like any other setting, since the feature study chooses nothing.

## 5. Very basic baselines

Each uses one source of information in the simplest way; a model must beat them to show it does more than learn an average.

| Baseline | Forecast |
| --- | --- |
| Base rate | Success rate of the fitting rows |
| Format rate | Success rate of the exercise's format (base rate if the format is absent) |
| Learner rate | (successes + 1.5) / (answers + 3) over the learner's history |
| Exercise rate | (successes + 3 × base rate) / (answers + 3) of the fitting learners on the same exercise |

The prior weight of 3 keeps one or two answers from giving an extreme forecast. On a newly worded exercise the exercise rate falls back to the base rate.

## 6. Feature study (development folds, logistic regression)

It describes what each block adds and chooses no input, since choosing on the outer folds would make every later outer score optimistic. It runs on the 5 outer splits with the logistic family's start settings ([section 7](#7-candidate-models)); two input definitions it uses were set after its results ([Changes](CHANGES.md#inputs-and-report-of-step-4-after-its-review)), so its outer error is slightly optimistic.
- Spearman correlation of each numeric feature with full credit on each outer fold's scored rows; correlated feature pairs (|ρ| ≥ 0.7).
- The ladder of input sets, each against the previous, also with C chosen per set on the inner splits (ties within 0.0005 to the smaller C; an edge is reported, not widened), so that one fixed penalty does not favour some sets.
- Each block alone; each block left out of H+S+T+R+L (and S+T against S); each alternative in place of its block; H and H+S against the learner and format rates.
- R on new-wording answers whose stem a fitting row shares, and on the others; T and R added within each format.

Every comparison is reported on the three panels with the number of folds where the first is lower. With 31 comparisons on three panels and 14 on new wording only, the study describes; it does not test.

## 7. Candidate models

| Family | Grid (simplest first) |
| --- | --- |
| Very basic baselines | none |
| BKT | skill = all, lesson, format |
| Rasch, AFM, PFA | C ∈ {10⁻⁴, 10⁻³, 0.01, 0.1, 1, 10} |
| **Logistic L2** on an input set | Coordinate search, two passes: input set; encoder × fields; components per field ∈ {2, 4, 8, 16, 32}; k ∈ {10, 20, 40, 80, 160} × p ∈ {1, 2, 3, 4, 6, 8, 12, 16, 24}; C ∈ {10⁻⁴, 3·10⁻⁴, …, 3, 10}. Start: H+S+T+R, E5 three fields, 8 components, k = 20, p = 4, C = 0.1 |
| Matrix factorization | K ∈ {1, 2, 4} factors; λ ∈ {10, 1, 0.1, 0.01} |
| Hierarchical item response | τ_ability ∈ {0.75, 1, 1.5}; τ_item ∈ {1, 1.5, 2, 3}; components ∈ {8, 16, 32}; τ_text ∈ {0.05, 0.1, 0.2} |
| Gradient-boosted trees on an input set | leaves ∈ {2, 4, 8, 16}; iterations ∈ {100, 300, 1000}; learning rate ∈ {0.01, 0.03, 0.1} |
| MLP on an input set | width ∈ {8, 16, 64}; α ∈ {100, 10, 1, 0.1, 0.01, 0.001} |
| DKT, SAKT, simpleKT, AKT, EERNN, EKT | width ∈ {8, 16, 32}; weight decay ∈ {0.1, 0.01, 0.001}; epochs ∈ {1, 2, 3, 6, 9, 15}; exercise features yes/no (EERNN, EKT always read the text) |
| SmolLM2-360M, Qwen2.5-0.5B, Llama 3.2 1B | Fixed recipe (below) |
| Average of two | Logit average of the two best families on the inner folds |

The families cover the main ideas about what predicts a first answer, from success rates to language models. SVMs and kernel ridge give scores, not probabilities, so they are not candidates.

**What defines each family** (details in [`forecasting/models/`](../forecasting/models/) and [`analysis_settings.py`](../analysis_settings.py)):
- **Rasch, AFM, PFA:** L2 logistic regressions, intercept not penalized; the skill is the format, since more than half of the lessons have a single learner. Rasch: ability and a difficulty per exercise (0 if unseen). AFM: ability, and per format an easiness and a learning rate. PFA: per format an easiness and weights for earlier successes and failures.
- **BKT:** initial knowledge, learning, guess and slip per skill (no forgetting), maximum likelihood, guess and slip below ½ so that "knows" cannot mean a likely failure. Rows without a lesson form one skill; an unseen skill takes the one-skill parameters.
- **Matrix factorization, hierarchical model:** learner and exercise parameters; an unseen exercise takes its parameters from its text components, all that is known of it (by ridge regression for the factorization; for the hierarchical model, the prior b ~ N(x·w, τ_item²), fitted by MAP with θ ~ N(0, τ_ability²) and w ~ N(0, τ_text²)).
- **Trees:** scikit-learn's histogram gradient boosting (the method of LightGBM; Ke et al. 2017) without early stopping, the number of iterations being a setting. **MLP:** one ReLU hidden layer.
- **Sequence models:** short PyTorch reimplementations that keep each model's main idea, so that all six read the same exercise vectors and share one grid ([Changes](CHANGES.md#points-that-protocol-section-7-left-open-before-step-5)).
- **Held-out learners.** Every scored learner is new, so a learner parameter (ability in Rasch, AFM and the hierarchical model; the learner factor of matrix factorization; BKT's knowledge) starts at the population value and, as the tutor would, is re-estimated before each answer from the learner's history only, other parameters fixed, with the model's own penalty as prior, which shrinks it toward the population when the history is short. PFA, the sequence models and the language models read the history directly.

**Tuning.**
- **Inner loss:** log loss on new wording over the outer fold's 4 inner splits, pooled. Among settings within 0.0005 of the lowest, the first in grid order wins: a smaller difference is noise, and the first is the simplest.
- **Logistic search:** one setting (or dependent pair) at a time from the start, two passes, so that each setting can adjust once the others have moved: about 140 of the grid's 148,500 combinations per outer fold. Text settings are searched only when the set holds T, neighbour settings only when it holds R, since a setting with no effect would tie everywhere.
- **Widening:** an edge chosen in an outer fold widens the grid one step on that side (continuing the ratio of the last two values, e.g. C = 30 after 3 and 10; three significant figures, whole numbers for counts) and reruns that fold's whole search, at most three times per setting, so no family is held back by a narrow grid and the search stays finite. Lists of options (input sets, encoders, fields, BKT skills, the features switch) are not widened.
- **Shared settings:** trees and MLP take the logistic family's text and neighbour settings from the same outer fold, choosing their own input set; matrix factorization takes its text representation, the hierarchical model its encoder and fields; DKT and the other five sequence models take its text settings (encoder, fields, components per field) for their exercise features. Searching the text again would multiply every grid, and the logistic choice was made on the same inner splits.
- The chosen setting's forecasts on the 4 inner splits and on the outer split are saved for [section 8](#8-choosing-one-model).

**Language models**, one GPU each ([recipe and runs](../other_studies/complete_study/language_models/README.md)):
- **Prompt:** the earlier exercises, most recent first, each with format, text and "correct" or "wrong", then the current exercise and "Answer:"; the oldest are dropped to fit 512 tokens. Forecast: the two-way softmax of the next-token scores of " correct" and " wrong"; training uses that token's loss only, so the model learns the forecast, not the prompt.
- **Recipe:** LoRA (r = 16, α = 16) on the attention layers of SmolLM2 and Llama; the last two blocks and the output head of Qwen2.5-0.5B; learning rate 2·10⁻⁴, weight decay 0.01, one epoch, batch 16, seed 2027 before each fit, fixed model revisions. Untuned, since a grid would multiply the 25 GPU fits per model, but fitted on all 25 splits and judged by the same rule as every family.
- **Controls**, on the outer splits: texts shuffled among exercises (does the model use the text it forecasts?); zero-shot (what does fine-tuning add?).
- **Secondary runs**, on the outer splits, never in the choice: longer prompts (Qwen2.5-0.5B up to 8,192 tokens, the other two at 2,048), since at 512 tokens no learner with 10 or more earlier answers fits whole, and there the other families gain; the recipe rerun, and with seeds 3027 and 4027; forecasts on the fitting rows.
- **Data:** only what the models read leaves the local machine, encrypted; the test rows only in step 8, under their own key ([Data, section 9](DATA.md#9-data-sent-to-the-gpu-cluster)).

## 8. Choosing one model

The rule is fixed in advance, so that the choice cannot follow the results, and prefers the simpler family unless a more complex one is clearly better.

**Inside each outer fold, on its inner splits:**
1. Each family takes its setting with the lowest inner log loss on new wording (ties within 0.0005 to the simpler).
2. Families are taken in order of simplicity: very basic baselines, BKT, Rasch, AFM, PFA, logistic, matrix factorization, hierarchical, trees, MLP, DKT, SAKT, simpleKT, AKT, EERNN, EKT, SmolLM2, Qwen, Llama, average. The current choice starts at the best very basic baseline.
3. A family replaces the current choice only if, on the inner forecasts, its mean difference on new wording is **−0.002** or less with the 95% interval below zero, and on all activities **+0.001** or less.

The margins were fixed before step 5. The margin of 0.002 keeps a more complex family from winning by a difference too small to matter; the tolerance of 0.001, half the margin, keeps a winner on new wording from losing more on the use question than it gains on the main one. The inner forecasts are optimistic, since each family chose its setting on them (the average of two slightly more so); the honest estimate is the nested outer score:
- **Outer score of the procedure:** in each outer fold, the outer forecasts of the family chosen there; together, one forecast per development answer, scoring the whole procedure, choosing included.
- **Holm.** Every completed family's outer score minus the procedure's, on new wording and all activities: two-sided bootstrap p-values from 20,000 learner draws (with 2,000, no Holm-adjusted p-value among some thirty could fall below about 0.03), adjusted by Holm (1979), which keeps the chance of any false finding at 5% without assuming the tests independent.
- **Also reported:** how often each family is chosen; as sensitivity, the rule without margins and the families ranked by nested outer score.

**Final model.** The same procedure with the 5 outer splits in place of the inner ones, so that it uses every development learner: every family tuned again (grids restarting from [section 7](#7-candidate-models)), the language models keeping their recipe and outer forecasts. The rule gives the final model; every family's final setting is kept for the test.

## 9. Test

Scored once, in step 8, after every family is fitted on all development learners, and opened once for both studies: each saves its test forecasts with their SHA-256, neither computes a test score before both are saved, and a score is computed only while both files match their SHA-256 ([`test_forecasts.py`](../forecasting/evaluation/test_forecasts.py)). Otherwise a test score seen by one study could steer the other's models; the checksum shows that no forecast changed after scoring began. The report study's test: [its protocol, section 8](REPORT_STUDY_PROTOCOL.md#8-test).

- **Primary comparisons**, on new wording and all activities (six p-values, Holm-adjusted): the final model against the base rate, against the best very basic baseline, and against the best other family on the final tuning (excluding the baselines and the average of two; ties within 0.0005 to the simpler).
- **Secondary**, uncorrected: every other family, AUC, RMSE, accuracy, calibration, per-learner averages, and the breakdowns of [section 10](#10-checks-on-development-secondary).
- Every number is reported as it comes, including a comparison that goes against the final model.

## 10. Checks on development (secondary)

These checks describe the final model; none changes the choice.

- **Over- and underfitting:** validation curves of the logistic penalty and components; learning curves on 25–100% of the fitting learners (three draws of learners).
- **Errors:** loss and calibration by format, language, earlier answers, account class and learner activity; the most confident errors. One improvement derived from them is tried with the rule of [section 8](#8-choosing-one-model) and reported whatever it shows, so that looking at the errors cannot become a search for a better score.
- **Use of the text:** the final model refitted with texts shuffled among exercises.
- **What the model uses:** for the logistic family, standardized coefficients summed by block (and per input); otherwise, permutation importance by block.
- **Stability:** the final procedure on 10 × 5 repeated learner splits.
- **Deployment:** learners who started after the 60th, 70th and 80th percentiles of start dates, scored by a model fitted on earlier ones; held-out topics.
- **Robustness:** [section 8](#8-choosing-one-model) with the Brier score.

## 11. Ethical risk

- **Stakeholders.** Learners; Scholé and its tutor; teachers and organizations using it.
- **Risk.** Forecasts systematically wrong for learners with little history or for some account classes, so the tutor helps too late or too often (Baker and Hawn 2022; Kizilcec and Lee 2022). The label also records typing slips, unclear wording and grading rules, which may differ between groups.
- **Criterion.** Group calibration: among answers forecast at r, a share r earns full credit in every group. The tutor uses the probability, so a forecast must mean the same in every group; unlike equal forecasts or equal error rates, this allows groups to differ in how often they earn full credit.
- **Measure** (slicing analysis; Gardner, Brooks and Baker 2019): for the final model, on development and test, loss and calibration by group, with intervals and group sizes, so that a gap in a small group is not read as certain.
- **Mitigation**, each kept only if it passes the rule of [section 8](#8-choosing-one-model): indicators of 0, 1 and 2 earlier answers with a fitted offset, since the history says almost nothing about a learner who has just started; and recalibration by group (Platt scaling on the inner forecasts). The report states what changed or what prevents a fix.

## Names

| Name | Meaning |
| --- | --- |
| Account class | Public, organization, education or research-participant account, as Scholé records it |
| Calibration error | Forecasts in ten equal-width bins; the gap between mean forecast and share of full credit in each bin, averaged weighted by answers |
| Input block, input set | **H**, **S**, **T**, **R**, **L** ([section 4](#4-candidate-inputs)); a set joins blocks, e.g. H+S+T |
| Model family | A model type with its own grid, tuned on the inner splits ([section 7](#7-candidate-models)) |
| New wording, near match | See [section 2](#2-data) |
| Fold, split; outer, inner | Learners in 5 folds; a split fits on some folds (*fitting rows*) and scores another (*scored rows*); 5 outer splits, each with 4 inner splits ([section 2](#2-data)) |
| Panel | The answers a score is computed on: new wording, near matches, or all activities ([section 3](#3-scores)) |
| Very basic baseline | A simple success rate: of the fitting rows overall (base rate), per format (format rate) or per exercise (exercise rate), or of the learner's own earlier answers (learner rate) ([section 5](#5-very-basic-baselines)) |
| Nested score | The outer score of a procedure that chooses its settings on the inner splits ([section 8](#8-choosing-one-model)) |
| Holm adjustment | Raises each p-value of a family of comparisons so that the chance of any false finding stays below 5% (Holm 1979) |
| Rule; current choice | The fixed choice rule: families taken from the simplest, each replacing the *current choice* (the family kept so far, first the best very basic baseline) only if lower on new wording by at least the margin of 0.002, with its interval below zero, and not higher on all activities by more than the tolerance of 0.001 ([section 8](#8-choosing-one-model)) |
| Clear | A difference whose 95% learner-bootstrap interval excludes 0 ([section 3](#3-scores)); for primary comparisons, also a Holm-adjusted p below 0.05 |
| Primary, secondary | Primary: the comparisons fixed in advance and Holm-adjusted together ([section 9](#9-test); the report study's 12: [its protocol, section 6](REPORT_STUDY_PROTOCOL.md#6-comparison-on-development)); secondary: every other result, uncorrected, choosing nothing |
| Gain | A model's improvement over a reference: the reference's log loss minus the model's, the difference with its sign turned (above 0 is better) |
| Final tuning | Every family tuned again on the 5 outer splits, so that it uses every development learner; its setting is the one fitted for the test ([section 8](#8-choosing-one-model)) |
| Ladder | The input sets added one block at a time, each against the previous ([section 6](#6-feature-study-development-folds-logistic-regression)) |
| Main model; reference models | The report study's three models, one per idea: logistic regression, DKT, the large language model; the reference models, which a main model must beat, are the very basic baselines and the literature baselines BKT, Rasch, AFM and PFA ([report study protocol, section 3](REPORT_STUDY_PROTOCOL.md#3-models)) |
| Package | The encrypted file of rows (only the fields the language models read) and splits sent to the GPU cluster; the test has its own, under its own key ([Data, section 9](DATA.md#9-data-sent-to-the-gpu-cluster)) |
| Part; signature | A part: the forecasts of a language model on one split under one condition (with the fit, if any), saved as one encrypted file; its signature: the SHA-256 of the configuration that ran it, which the import checks ([the large language model](../report_study/large_language_model/README.md#how-each-result-is-saved)) |
| Terms of the report | Newly worded = new wording; near-identical text = near match; simple baselines = very basic baselines; training answers = fitting rows; first answers = first attempts (rows); all exercises = all activities; main comparisons = primary comparisons; held-out folds = outer folds; OpenAI embeddings = Azure vectors; open answers = written answers |
| Stem, context, options | The question (or the text with blanks, or the title of a list exercise); the scenario shown with it; the choices |
| C | Inverse strength of the L2 penalty: smaller C, stronger penalty |
| BKT | A hidden "knows / does not know" state per skill (Corbett and Anderson 1994) |
| Rasch | One ability per learner, one difficulty per exercise (Rasch 1960) |
| AFM | Ability plus, per skill, an easiness and a learning rate (Cen, Koedinger and Junker 2006) |
| PFA | Counts of earlier successes and failures per skill (Pavlik, Cen and Koedinger 2009) |
| DKT | A recurrent network over the answers (Piech et al. 2015) |
| SAKT, AKT, simpleKT | Knowledge tracing with attention (Pandey and Karypis 2019; Ghosh, Heffernan and Lan 2020; Liu et al. 2023) |
| EERNN, EKT | Knowledge tracing that reads the text (Su et al. 2018; Liu et al. 2021) |
| LoRA | Small trainable matrices added to a frozen language model (Hu et al. 2022) |
| τ | Prior standard deviation of a group of parameters in the hierarchical model |
| E5 | `intfloat/multilingual-e5-small`, a multilingual text encoder (Wang et al. 2024) |

## References

- Allal, L. B., et al. (2025). SmolLM2: When smol goes big. arXiv:2502.02737.
- Baker, R. S., and Hawn, A. (2022). Algorithmic bias in education. *International Journal of Artificial Intelligence in Education*, 32, 1052–1092.
- Cawley, G. C., and Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11.
- Cen, H., Koedinger, K., and Junker, B. (2006). Learning factors analysis. *Intelligent Tutoring Systems*.
- Corbett, A. T., and Anderson, J. R. (1994). Knowledge tracing. *User Modeling and User-Adapted Interaction*, 4(4).
- Dettmers, T., et al. (2023). QLoRA: Efficient finetuning of quantized LLMs. *NeurIPS*.
- Gardner, J., Brooks, C., and Baker, R. (2019). Evaluating the fairness of predictive student models through slicing analysis. *Proceedings of LAK 2019*, 225–234.
- Ghosh, A., Heffernan, N., and Lan, A. S. (2020). Context-aware attentive knowledge tracing. *KDD*.
- Gneiting, T., and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477).
- Grattafiori, A., et al. (2024). The Llama 3 herd of models. arXiv:2407.21783.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2).
- Hu, E. J., et al. (2022). LoRA: Low-rank adaptation of large language models. *ICLR*.
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*.
- Kizilcec, R. F., and Lee, H. (2022). Algorithmic fairness in education. In W. Holmes and K. Porayska-Pomsta (eds.), *The Ethics of Artificial Intelligence in Education*, Routledge.
- Liu, Q., et al. (2021). EKT: Exercise-aware knowledge tracing for student performance prediction. *IEEE Transactions on Knowledge and Data Engineering*, 33(1).
- Liu, Z., et al. (2023). simpleKT: A simple but tough-to-beat baseline for knowledge tracing. *ICLR*.
- OpenAI (2024). New embedding models and API updates. OpenAI.
- Pandey, S., and Karypis, G. (2019). A self-attentive model for knowledge tracing. *Educational Data Mining*.
- Pavlik, P. I., Cen, H., and Koedinger, K. R. (2009). Performance factors analysis. *Artificial Intelligence in Education*.
- Pelánek, R. (2015). Metrics for evaluation of student models. *Journal of Educational Data Mining*, 7(2).
- Piech, C., et al. (2015). Deep knowledge tracing. *NeurIPS*.
- Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115.
- Qwen Team (2026). Qwen4-35B-A3B. Model card, Hugging Face, revision c93e56b.
- Rasch, G. (1960). *Probabilistic Models for Some Intelligence and Attainment Tests*. Danish Institute for Educational Research.
- Su, Y., et al. (2018). Exercise-enhanced sequential modeling for student performance prediction. *AAAI*.
- Varma, S., and Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, 7, 91.
- Wang, L., et al. (2024). Multilingual E5 text embeddings: A technical report. arXiv:2402.05672.

### Software

- Dettmers, T., et al. (2022). LLM.int8(): 8-bit matrix multiplication for transformers at scale. *NeurIPS*. (bitsandbytes)
- Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585.
- Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, 9(3).
- Mangrulkar, S., et al. (2022). PEFT: State-of-the-art parameter-efficient fine-tuning methods. Software, Hugging Face.
- McKinney, W. (2010). Data structures for statistical computing in Python. *Proceedings of the 9th Python in Science Conference*.
- Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS*.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12.
- Virtanen, P., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods*, 17.
- Wolf, T., et al. (2020). Transformers: State-of-the-art natural language processing. *EMNLP: System Demonstrations*. (with `huggingface_hub` to download the models at their pinned revisions)
- The Python Cryptographic Authority. cryptography (Fernet), the encryption of the GPU packages and runs. Software.
