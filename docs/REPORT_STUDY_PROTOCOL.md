# Protocol of the report study

The **complete study** ([`other_studies/`](../other_studies/README.md)) compares 20 model families on the same data and chooses one by a fixed rule ([PROTOCOL.md](PROTOCOL.md)). The **report study** takes one main model for each of three ideas about what predicts a first answer and gives the three the same careful tuning and diagnostics, which a broad comparison cannot. Its main models were fixed after the complete study had scored its families by cross-validation (step 5) and before any test outcome was read, so the test ([section 8](#8-test)) is the one comparison none of these choices has seen. This page holds only what is specific to the report study; every other rule is in [PROTOCOL.md](PROTOCOL.md).

## 1. Question

The question of [PROTOCOL.md, section 1](PROTOCOL.md#1-question), at the two levels of [its section 3](PROTOCOL.md#3-scores): the log loss on **new wording** (main question) makes every choice; the log loss on **all activities** (use question) is a constraint.

## 2. What the two studies share

So that their numbers can be compared, sections 2 to 7 of [PROTOCOL.md](PROTOCOL.md) apply unchanged: data, splits and new-wording mask; scores and learner bootstrap; input blocks and sets; very basic baselines and feature study; tuning rules (inner loss, ties, widening, held-out learners).

## 3. Models

**Reference models** show what a main model must beat. Tuned with the shared code, which is deterministic, their forecasts are those of the complete study's step 5:
- **Very basic baselines:** the base rate, and the very basic baseline chosen in each outer fold.
- **Knowledge-tracing literature:** BKT, Rasch, AFM and PFA; the *best literature baseline* has the lowest log loss on new wording over the 5 outer folds.

**Main models:**

| Main model | Idea tested | Why this model |
| --- | --- | --- |
| **Logistic regression on the input blocks** | Hand-built summaries of the learner's history and of the exercise are enough | Extends AFM and PFA, logistic regressions on counts of earlier answers, with the inputs of the feature study |
| **DKT** | The dynamics of the answer sequence must be learned | The reference model of deep knowledge tracing; with exercise features, it can forecast an exercise it has never seen |
| **A large language model** | The text of the exercise must be understood | The only family that reads text natively. The complete study's language models have 0.36 to 1 billion parameters and a 512-token prompt; this one has 35 billion (about 3 billion active per token) and is also tried with a longer prompt |

The other families would add cost, not an idea: MLP and boosted trees read the logistic model's inputs; SAKT, simpleKT and AKT are other sequence models; EERNN and EKT combine the sequence and the text.

## 4. The same care for each main model

A comparison of ideas is fair only if no model gets more tuning, more seeds or closer diagnostics than the others.

- **Tuning:** in each outer fold on its 4 inner splits, by the inner log loss on new wording, over a grid declared below before any main model is scored. An edge widens the grid by the rule of [PROTOCOL.md, section 7](PROTOCOL.md#7-candidate-models), except for categorical settings, which have nothing beyond their ends, and for the language model, where each new value would need 25 more fits of a large model.
- **Seeds:** the seed moves a sequence model's forecasts by up to 0.007 ([complete study, step 5](../other_studies/complete_study/RESULTS.md#step-5-tune-the-model-families)), as much as the differences sought, so DKT averages three seeds; logistic regression has none. The language model, costly to fit, tunes and chooses with one seed; a second seed (2028) reruns its outer and test fits, to measure how far the seed moves it and whether that covers its gap to the other models; it chooses nothing.
- **Diagnostics:** the same for each ([section 7](#7-diagnostics-on-development)).
- **Settings tried** per outer fold: about 140 for logistic, about 200 for DKT, at most 4 for the language model. The more settings a model tries, the more optimistic its inner score, so the models are compared on outer scores.

## 5. The main models in detail

**Logistic regression:** the logistic family of [PROTOCOL.md, section 7](PROTOCOL.md#7-candidate-models): same grid, coordinate search, start and code.

**DKT, average of three seeds:** the DKT family of [PROTOCOL.md, section 7](PROTOCOL.md#7-candidate-models), tuned with seed 2027. The chosen setting is refitted with seeds 3027 and 4027 on the same splits and the three fits' logits are averaged; tuning once keeps the extra cost to two fits per split. The final setting is chosen on the 5 outer splits as for the final model of [PROTOCOL.md, section 8](PROTOCOL.md#8-choosing-one-model), then averaged over the same seeds.

### Large language model

**Model** ([package, fit and runs](../report_study/large_language_model/README.md)): Qwen4-35B-A3B, the most recent Qwen model of this size, a mixture of experts with about 3 billion active parameters: a large model at about the cost per token of a 3-billion-parameter one. It is read at a fixed revision and held in 4 bits (NF4, computation in bfloat16), since in bfloat16 its weights alone take about 70 GB; each fit spreads it over four GPUs.

**Recipe:** that of the small language models ([PROTOCOL.md, section 7](PROTOCOL.md#7-candidate-models)), so that a difference from them reflects the model, not the recipe: same prompt and forecast, weight decay 0.01, one epoch, effective batch 16, seed 2027. Three changes fit training in GPU memory: LoRA (r = 16, α = 16) on every linear layer of the attention blocks; gradient checkpointing, which recomputes activations instead of storing them; at 2,048 tokens, micro-batches of 4 instead of 8.

**Grid** (simplest first, small since each setting runs on the 25 splits): prompt length ∈ {512, 2,048} tokens; learning rate ∈ {2·10⁻⁴, 10⁻⁴}. At 512 tokens, the median learner with 10 or more earlier answers shows only 4 of them ([`history_in_prompt.md`](../results/other_studies/complete_study/step_05_tune_model_families/language_models/history_in_prompt.md)); the longer prompt tests whether showing more helps. 2·10⁻⁴ is the small models' learning rate; 10⁻⁴ tests whether the larger model needs a gentler update.

**Controls**, on the outer splits at the chosen setting, as for the small models: zero-shot and texts shuffled among exercises.

## 6. Comparison on development

Every comparison uses the nested outer forecasts, which include the cost of choosing.

**Primary comparisons**, each paired by answer on new wording and on all activities, the 12 p-values Holm-adjusted together ([PROTOCOL.md, section 8](PROTOCOL.md#8-choosing-one-model)):
- each main model against the very basic baseline: does each idea beat a simple success rate?
- logistic against DKT, logistic against the language model, DKT against the language model: which idea forecasts better?

**Secondary results**, uncorrected: each main model against the best literature baseline; AUC, RMSE, accuracy and calibration; the gain by the learner's number of earlier answers (0–2, 3–9, 10–49, 50 or more), since a model that reads the history can gain only where there is one; the gain by exercise kind ([below](#reading-the-results-by-exercise)).

**Recommended model:** the rule of [PROTOCOL.md, section 8](PROTOCOL.md#8-choosing-one-model), with its margins, in the order very basic baseline, BKT, Rasch, AFM, PFA, logistic, DKT, language model; the nested outer score of this whole procedure is reported.

### Reading the results by exercise

Two descriptions of the exercise, from what is displayed, never from an outcome, fixed before any main model is scored. Neither is an input or a criterion, so neither can change a choice; all results by them are secondary.
- **Exercise kind**, by what the learner has to do: *choose one answer* (one part, chosen among options: multiple choice, and fill in the blank with one blank); *several parts* (two or more blanks, items, pairs or positions); *write the answer* (open answers).
- **Text difficulty within a format:** thirds of the number of words of the displayed exercise; for multiple choice and fill in the blank, also thirds of the highest word overlap between two options, since similar options are harder to tell apart. Compared only within a format, because formats differ both in length and in full credit.

Step 2 reports full credit by kind and by third; steps 4, 6 and 7, the feature-study comparisons, the gains and the errors by kind.

## 7. Diagnostics on development

The same for each main model ([section 4](#4-the-same-care-for-each-main-model)):
- **Overfitting by choice:** tuning curves; the outer score against the inner score.
- **Overfitting by fit:** the loss on the model's own fitting rows against the outer loss; for logistic and DKT, learning curves.
- **Calibration** on new wording and on all activities, since the tutor uses the probability itself.
- **Errors** by format, exercise kind and number of earlier answers; the most confident errors.
- **Use of the text**, each model deprived of it in its own way: logistic without block T and with the texts shuffled among exercises, DKT without exercise features, the language model with shuffled texts.
- **Practical size:** the share of new-wording answers whose forecast moves by more than 0.1 from the format rate's.
- **The language model's seed:** its second seed against the first; logistic regression against the second seed and against the average of the two.

## 8. Test

Opened once for both studies, by the rule of [PROTOCOL.md, section 9](PROTOCOL.md#9-test). This study's step 8 scores its own models, each fitted on all development learners:
- **Models scored:** the three main models at their final settings; the base rate, the best very basic baseline and the four literature baselines.
- **Primary comparisons:** the 12 of [section 6](#6-comparison-on-development), Holm-adjusted together, every number reported as it comes. With a quarter of the development learners, its intervals are about twice as wide: it can confirm that the main models beat the format rate, but is not expected to separate them from each other.
- **The language model's second seed:** the main model is the first seed, as on development; the second seed and the average of the two seeds' logits are compared with it and with logistic regression, as in [section 7](#7-diagnostics-on-development).

## 9. Ethical risk

[PROTOCOL.md, section 11](PROTOCOL.md#11-ethical-risk) applies to the recommended model, the one the tutor would use, with its groups, learner activity included, on development and on the test. Group calibration is also reported, as a secondary result, for the other two main models, so that a fairness problem specific to one idea is not missed.
