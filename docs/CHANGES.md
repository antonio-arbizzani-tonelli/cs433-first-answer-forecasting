# Changes to the protocol

Every change to the [protocol](PROTOCOL.md) made after the analysis started, in order: what changed, why, and what had been seen, which decides whether the change could have favoured a result. No change was chosen by looking at a score it could change, and none read a test outcome.

## The changes that matter for the results

Most entries below write out details or add descriptions that choose nothing. These are the ones a reader of the results should know:

- **The report study's three models were fixed knowing the complete study's cross-validation scores**, before any test outcome was read; only their test scores are free of that comparison ([details](#the-report-study-before-step-6)).
- **Two input definitions changed after the feature study** (text vectors standardized, retrieval vectors centred), so the feature study's outer error is slightly optimistic; it chooses nothing ([details](#inputs-and-report-of-step-4-after-its-review)).
- **A coding error in simpleKT and AKT was corrected after step 5 and before step 6**: simpleKT 0.663 → 0.665 on new wording, AKT unchanged ([details](#a-coding-error-in-simplekt-and-akt-found-after-step-5)).
- **Every language-model run was redone before any forecast came back**, with the seed set before the LoRA matrices are created and the output layer in float32 ([details](#language-models-fixes-and-secondary-runs-before-any-language-model-forecast-came-back)).
- **The large language model runs in 4 bits on a grid that is not widened**, for memory and cost, decided before any of its forecasts was scored ([4 bits](#the-language-models-precision-before-its-first-forecast), [grid](#the-large-language-models-grid-and-runs-before-any-of-its-forecasts-was-scored)).
- **Its second seed was added after step 7** and chooses nothing: steps 5 and 6 keep the first seed, and on the test it is compared without choosing ([development](#a-second-seed-of-the-large-language-model-after-step-7), [test](#the-second-seed-on-the-test-before-any-test-forecast)).
- **The improvement of the complete study's step 7 was chosen after reading its errors**, so its development score is not an estimate on new learners; the model sent to the test stays that of its step 6 ([details](#the-improvement-of-protocol-section-10-before-it-ran)).

The full record follows, in order.

## Data and rules written out, after step 1

Seen: the prepared data; no forecast scored.

- **The history is cut when the exercise is shown**, not when it is answered: an answer submitted in between was not known when the forecast would be made (10 rows change).
- **Implicit rules written out**, so that none is left to decide once scores exist: the parameters of held-out learners ([section 7](PROTOCOL.md#7-candidate-models)), the splits and order of execution ([section 8](PROTOCOL.md#8-choosing-one-model)), and the exercise rate's prior weight of 3, like the learner rate's ([section 5](PROTOCOL.md#5-very-basic-baselines)).

## Scores, after the review of step 3

Seen: the scores of the very basic baselines; no choice changes, since only the log loss on new wording chooses.

**The AUC is the mean of the folds' AUCs** ([section 3](PROTOCOL.md#3-scores)): a pooled AUC would also rank the separately fitted folds against each other, so even a forecast constant within each fold would get one.

## Inputs, before step 4

Seen: no input scored.

The extended history, the extended structure and block L become **short fixed lists** ([section 4](PROTOCOL.md#4-candidate-inputs)), so that every feature can be read and checked. Written out: retrieval and its priors; text vectors once per displayed string, the options field and the model revisions; the feature study's splits and start settings ([section 6](PROTOCOL.md#6-feature-study-development-folds-logistic-regression)); partial credit kept for the extended history ([section 2](PROTOCOL.md#2-data)).

## Inputs and report of step 4, after its review

Seen: the results of the feature study. Step 4 chooses nothing, but these changes alter its numbers, and the first two change input definitions that step 5 uses, so the feature study's outer error is slightly optimistic ([section 2](PROTOCOL.md#2-data)).

- **Text vectors are standardized before the principal components**: a few very large dimensions of the frozen Qwen vectors would otherwise take all the components.
- **Retrieval vectors are centred**: otherwise any two E5 stems have a cosine near 0.8, and block R's weights barely differ between close and distant stems.
- **Associations are computed on the scored rows**, which give five separate estimates; the fitting rows of the five splits overlap.

## Three more descriptive studies in step 4, and definitions

Seen: the first feature study. Each study targets a weak point of the first and chooses nothing ([section 6](PROTOCOL.md#6-feature-study-development-folds-logistic-regression)): **the ladder with a chosen penalty**, since one C may suit some input sets better than others; **each block left out of the full set**, since the ladder's order makes a block's value depend on the blocks already in; and **text and other learners by format**, in case they help only some formats.

## Points that protocol section 7 left open, before step 5

Seen: no forecast of step 5. Written out: the inner loss, the tie rule, the logistic coordinate search and the widened values; which settings other families take from the logistic family; every family's details and "the penalty as prior" for held-out learners; the forecasts saved for [section 8](PROTOCOL.md#8-choosing-one-model).

**The logistic family searches its text and neighbour settings only when its input set holds T and R.** Otherwise such a setting has no effect, ties everywhere and widens its grid edge for nothing, as small trial grids showed.

## Details of protocol section 8, while step 5 ran

Seen: the settings chosen in step 5, but no loss.

- **Written out:** the forecasts that choose, the exact rule, the procedure's outer score, the Holm correction and the final procedure.
- **Matrix factorization's penalty λ is listed strongest first**, since the tie rule takes the first setting in grid order and "simplest first" means strongest penalty first. Retuned, the family's choices and forecasts are the same.

## After the summary of step 5 and its review

Seen: the scores of step 5 for every family except the language models. The rule and its margins, fixed before step 5 ([section 8](PROTOCOL.md#8-choosing-one-model)), do not change.

- **p-values come from 20,000 bootstrap draws**: with 2,000, no Holm-adjusted p-value among some thirty could fall below about 0.03. Intervals keep 2,000 draws.
- **The reason for the margins is written down**, with a sensitivity check without them (reported only).
- **"Best other family" is defined** for the test ([section 9](PROTOCOL.md#9-test)), before any family is chosen.
- **Added, choosing nothing:** two more seeds, the logistic family without T, and the two text-reading families with the logistic start representation.

## A coding error in simpleKT and AKT, found after step 5

Seen: the scores of step 5; step 6 had not run.

When forecasting, both models gave every scored row the code of an unseen exercise, ignoring the difficulty learned for each exercise. Corrected and retuned with the same grids: simpleKT 0.663 → 0.665 on new wording, AKT unchanged at 0.671. The other sequence models have no per-exercise difficulty.

## Language models on the test, before step 6

Seen: no test outcome.

[Section 9](PROTOCOL.md#9-test) scores every family on the test, but no test row had been sent to the GPU. In step 8 each language model is therefore fitted once more on all development rows and forecasts the test rows, sent encrypted with their full credit, since a prompt lists the grades of earlier answers ([Data, section 9](DATA.md#9-data-sent-to-the-gpu-cluster)).

## Language models: fixes and secondary runs, before any language-model forecast came back

Seen: no forecast of a language model.

- **The seed is set before the LoRA matrices are created**, so a resumed session fits exactly as an uninterrupted one; **every run reads its model at a fixed revision**. The main runs are redone.
- **Qwen2.5-0.5B's output head is tied to the input embeddings**, which therefore train too; written down, the recipe unchanged.
- **The import checks every split**: a split cut short or a forecast that is not a probability stops it.
- **Secondary runs are added** (longer prompts, shuffled texts, two more seeds; outer splits, choosing nothing): at 512 tokens no learner with 10 or more earlier answers fits whole in the prompt ([`history_in_prompt.md`](../results/other_studies/complete_study/step_05_tune_model_families/language_models/history_in_prompt.md)), and those are the learners on whom the other families gain.
- **The output layer runs in float32** ([`train_language_model.py`](../report_study/large_language_model/train_language_model.py)): in half precision the two scores were rounded to steps of up to 0.125, so forecasts took only a few dozen values, as the format of the first returned files showed before any was scored. All runs are redone.

## Two descriptive additions, before step 6

Seen: the scores of step 5. Both choose nothing: **correlations between features** in step 4, to show why some blocks add nothing once others are in, and **what the final model uses**, in step 7.

## The report study, before step 6

Seen: the scores of step 5; no test outcome. Its three main models were thus chosen knowing the cross-validation scores; the comparison none of its choices has seen is the test.

A second study with its own [protocol](REPORT_STUDY_PROTOCOL.md) shares the data, folds, scores and tuning rules and studies three main models in depth instead of choosing among 20, which a four-page report could not present: logistic regression, DKT over three seeds, and a large language model (Qwen4-35B-A3B). Steps 1 to 4 move to [`report_study/`](../report_study/README.md) and the complete study's own steps to [`other_studies/complete_study/`](../other_studies/README.md); no result changes.

## Descriptive additions to steps 1, 2 and 4, before step 6

Seen: the results of steps 1 to 4; every earlier number is unchanged. Added: in step 1, a figure of how activities become rows and of the mix of development and test; in step 2, a catalogue of every field, figures of activities per learner and per exercise, available history and text length, full credit by account class and language with intervals, and partial credit by format; in step 4, full credit by decile of each block's strongest feature and the comparison figure split by question. **Exercise kind and text difficulty** are fixed from the displayed exercise before any main model is scored ([report study protocol](REPORT_STUDY_PROTOCOL.md#reading-the-results-by-exercise)); they describe results and are never an input or a criterion.

## The report study made self-contained, before its step 5

Seen: no forecast of the report study's step 5.

The report study tunes its baselines and logistic regression itself with the shared code, instead of reading the complete study's forecasts, so that it runs on its own. The code is deterministic, so the forecasts are the same.

## The language model's precision, before its first forecast

Seen: no forecast of the large language model.

The large model runs in 4 bits (NF4, computation in bfloat16), because in bfloat16 its weights alone take about 70 GB. The decision rests on memory alone, as the [report study protocol](REPORT_STUDY_PROTOCOL.md#5-the-main-models-in-detail) allows, and every setting of its grid uses the same precision.

## One test step per study, before any test forecast

Seen: no test forecast and no test outcome.

Each study scores the test in its own step 8, so that it runs from first step to last on its own. The test is still opened once: no score is computed before both studies have saved their test forecasts, and only while both files match their SHA-256 ([`test_forecasts.py`](../forecasting/evaluation/test_forecasts.py)), so neither study can adjust its forecasts after seeing the other's test score.

## Details of the checks of protocol section 10, before they ran

Seen: the final model of step 6; no check had run. Fixed in [`step_07_checks_on_development.py`](../other_studies/complete_study/step_07_checks_on_development.py); every check reads the final model at its final setting on the outer splits and chooses nothing.

- **Texts shuffled:** one permutation of the exercises in every fold; every text input changes with it.
- **Stability:** re-tuning every family on 50 splits would take days, so on 10 × 5 new learner splits (seeds 2028 to 2037) every family tuned locally, on the CPU, is refitted at its final setting; the language models are left out.
- **Deployment:** a learner starts at their first exercise; the held-out topics are the 4 largest categories, the others having fewer than 200 answers each.
- **Brier score:** the rule with and without its margins. **Mitigations** ([section 11](PROTOCOL.md#11-ethical-risk)): judged by the rule on the final model refitted on every split; Platt scaling with C = 1.

## The improvement of protocol section 10, before it ran

Seen: the errors of step 7 (most confident failures, calibration by group, mitigations), but not the improvement's own score.

The most confident failures are almost all multiple choice and matching, mostly from learners with 10 or more earlier answers. These formats are not forecast too high on average, so recalibrating by format would not help, and recalibrating by history or account class changes nothing. But a guess can earn full credit on multiple choice and not on an open answer, so the weight of the history may differ by format: **the 8 history summaries are multiplied by the 6 format indicators**, 48 inputs under the same penalty. It is judged by the rule, like the mitigations, and changes nothing that follows. Chosen after reading these errors, its development score is not an estimate on new learners, and the final model sent to the test stays that of step 6.

## Calibration by group on the test, before any test forecast

Seen: no test forecast and no test outcome.

Both test steps write calibration by group on the test, with the groups used on development, as [section 11](PROTOCOL.md#11-ethical-risk) asks; the report study adds its recommended model if it is not a main model. Test forecasts are saved once: a second run refuses to replace them, so the test cannot be forecast again after a look.

## The large language model's grid and runs, before any of its forecasts was scored

Seen: no score of the large language model.

- **Its grid is not widened:** with two values per setting every choice lies at an edge, and each new value would need 25 more fits of a large model.
- **The full grid runs on the 25 splits**; the rule that would have reduced it for lack of time, and the smaller fallback model, are dropped.
- **Each fit spreads the model over four GPUs of 40 GB**; at 2,048 tokens micro-batches hold 4 prompts instead of 8, the effective batch staying 16.
- **LoRA covers every linear layer of the attention blocks**, which in Qwen4 include the hyper-connection layers mixing the attention input, besides the query, key, value and output projections.
- **One set of runs enters the analysis**, fixed before any was scored; a backup run on other GPUs is not used.

## A second seed of the large language model, after step 7

Seen: the scores of steps 5 to 7 on development; no test outcome.

- **The language model's outer fits run again with a second seed** (2028), at the setting chosen in each fold. Its gap to logistic regression (0.006) is about as large as the seed moves a sequence model (up to 0.007; 0.005 for DKT), and the intervals hold the forecasts fixed, so they omit that variation. The second seed is reported in step 7 and chooses nothing: the choices and the nested score of steps 5 and 6 stay those of the first seed.

## The second seed on the test, before any test forecast

Seen: the scores of steps 5 to 7 on development; no test outcome.

The language model's test fit also runs with the second seed, so that the two-seed average read on development can be read on the test too. The main model on the test stays the first seed, and the 12 primary comparisons are unchanged; the second seed and the average are compared with it and with logistic regression, like DKT's seeds, without choosing anything.

## Three descriptions in step 7 and one group on the test, before any test forecast

Seen: the scores of steps 5 to 7 on development; no test outcome.

- **Step 7 of the report study adds three descriptions**, which choose nothing: logistic regression refitted with the exercise texts shuffled among exercises (the check of the complete study, for the report's own model); how far each main model's forecasts on new wording move from the format rate's; and calibration by learner activity, the grouping of [section 11](PROTOCOL.md#11-ethical-risk) that the complete study already used. Each answers a question that the report study used to answer only with numbers of the complete study.
- **Calibration on the test is reported by learner activity too**, in both studies, so that the groups on the test are those on development.
- **Step 8 of the report study refuses to save its test forecasts before the language model's two test runs are imported**, and refuses to fit anything once they are saved.

## Checks on step 8, before any test forecast

Seen: the scores of steps 5 to 7 on development; no test outcome.

- **The test forecasts are checked before their one save**: one probability from every model for each test answer, in order; anything else saves nothing.
- **Scoring checks the lock before it reads the test outcomes**, and the complete study saves nothing until every language model's test forecasts are imported, instead of reporting a missing one as not scored.
- **The GPU package is never written again** once it exists, since the runs are signed with its SHA-256.
- **The large language model's LoRA weights are decrypted on import** into `data/trained_models/language_model/`, so that the trained model is in the data archive.
- The checksums of both studies' test forecasts were committed to the repository before either study scored the test.
