# The report study

The scripts that make the report's results. They use only the shared code of [`forecasting/`](../forecasting/), the settings of [`analysis_settings.py`](../analysis_settings.py) and the data ([Data, section 8](../docs/DATA.md#8-get-the-data)). The language model's package (the encrypted file of rows and splits sent to the GPU cluster, [defined here](large_language_model/README.md#inputs)), prompt and fit, which the complete study's small language models reuse, are in [`large_language_model/`](large_language_model/README.md); only step 8 waits for the complete study's test forecasts. Question, main models and the reason for each rule: [protocol of the report study](../docs/REPORT_STUDY_PROTOCOL.md) and, for steps 1 to 4, the shared [protocol](../docs/PROTOCOL.md). Findings: [RESULTS.md](RESULTS.md).

Each step fixes what the later ones rely on: the data before any outcome is looked at, the description and very basic baselines before any model, the feature study before the tuning, the same nested tuning for every model, then the comparison and diagnostics. The test comes last, once every setting is final, as the only comparison no choice has seen.

## Run it

Installing, the data, threads, the byte-for-byte check and timings with the archive: [README](../README.md#reproduce). From the repository folder:

```powershell
python run_report_study.py
```

- Without arguments, this runs steps 1 to 7 in order; with step numbers, only these, for example `python run_report_study.py 2 3`. The data archive holds the delivery's files that step 1 reads, so every step runs from it.
- Before step 4, it computes the E5 and frozen-Qwen text vectors if missing (never with the archive, which holds them), downloading both models from Hugging Face into `data/downloaded_models/` (needs internet access).
- `python run_report_study.py report` draws the report's figures and results tables from `results/` and compiles `report/report.pdf` ([report](../report/README.md)).

**Steps 5 and 6 tune a model only when its forecast file is missing** (`<model>.csv.gz` in [what they write](#what-each-step-reads-and-writes)). To tune a model again, delete its file and run the step. DKT reads the text settings the logistic regression chose in the same fold: tune `logistic` before `dkt`, and when you delete logistic regression's forecast file, delete DKT's too. Models can be tuned on their own (`python report_study/step_05_tune_models.py logistic dkt`); the step then writes no summary, so run it once more without names to rebuild the tables.

**The test opens once for both studies** ([protocol, section 9](../docs/PROTOCOL.md#9-test)). Step 8 runs only when named and has two parts, `forecast` and `score`. `run_report_study.py 8` runs `forecast` if this study's test forecasts are not saved yet, then `score` if the complete study's are saved too; otherwise it prints that the scores wait for the complete study's forecasts. `run_complete_study.py 8` does the same for the complete study. From scratch, the order is therefore:

```powershell
python run_report_study.py 8                                   # the report study's test forecasts; its scores wait
python other_studies/complete_study/run_complete_study.py 8   # the complete study's test forecasts, then its scores
python run_report_study.py 8                                   # the report study's scores
```

- Each study makes its test forecasts once: `forecast` refuses to run once they are saved, and refuses to start before the language model's two test runs are imported.
- With the data archive, both studies' test forecasts are already saved and their SHA-256 are in Git (`results/report_study/step_08_score_the_test/test_forecasts_sha256.json` and its twin in the complete study): each command only checks the forecasts against them and scores them again, refitting nothing, so the order does not matter.

## The steps

| Step | Script | Run time on a laptop CPU |
| --- | --- | --- |
| 1 | [`step_01_build_dataset.py`](step_01_build_dataset.py) | under a minute |
| 2 | [`step_02_explore_data.py`](step_02_explore_data.py) | under a minute |
| 3 | [`step_03_very_basic_baselines.py`](step_03_very_basic_baselines.py) | seconds |
| before 4 | [`compute_text_vectors.py`](compute_text_vectors.py) | about half an hour, once |
| 4 | [`step_04_feature_study.py`](step_04_feature_study.py) | a few minutes |
| 5 | [`step_05_tune_models.py`](step_05_tune_models.py) | about 40 minutes for the models tuned on the CPU |
| 6 | [`step_06_compare_on_development.py`](step_06_compare_on_development.py) | `final_tuning`: about 15 minutes; `compare`: seconds |
| 7 | [`step_07_diagnostics.py`](step_07_diagnostics.py) | about 4 minutes |
| 8 | [`step_08_score_the_test.py`](step_08_score_the_test.py) | under a minute |

Times are from scratch; with the archive, steps 1 to 7 take about ten minutes in total (steps 5 and 6 load saved forecasts and only recompute scores and summaries, and the text vectors are already there). The language model is never fitted locally: its forecasts in `data/forecasts/report_study/language_model/` come from its GPU runs, and only the archive can restore them.

### Step 1. Build the dataset

Keeps one row per delivered exercise: the learner's first non-skipped answer, graded by the tutor's own rules ([Data, sections 2 to 6](../docs/DATA.md#2-from-the-delivery-to-8196-rows)). Draws the 143 test learners, splits the 571 development learners into 5 folds ([protocol, section 2](../docs/PROTOCOL.md#2-data)), marks for every split which scored exercises are newly worded, and writes the test outcomes to their own file, read only by step 8 and the language models' test package.

### Step 2. Explore the data

Describes the development rows: every field; the share of full credit by format, history, learner, group, exercise kind and text; how new the wording is. Of the test, it reads only the size.

### Step 3. Very basic baselines

Computes the four very basic baselines on the 25 development splits and, in each outer fold, chooses the one with the lowest log loss on newly worded exercises over the 4 inner splits ([protocol, section 5](../docs/PROTOCOL.md#5-very-basic-baselines)). The chosen baseline is the first current choice of step 6's rule and the reference of the primary comparisons.

### Before step 4. Text vectors

[`compute_text_vectors.py`](compute_text_vectors.py) computes once, on the CPU with the encoders at a fixed revision, an E5 and a frozen-Qwen vector of every displayed text (whole exercise, stem, context, each option). The Azure vectors come with the data; the script checks that they cover every text ([Data, section 7](../docs/DATA.md#7-text-vectors)).

### Step 4. Feature study

Fits one logistic regression at fixed starting settings on the 5 outer splits with different input sets ([protocol, sections 4 and 6](../docs/PROTOCOL.md#6-feature-study-development-folds-logistic-regression)): the five blocks added one by one (the *ladder*), alone and left out of the full set; other versions of each block; the ladder with a chosen penalty; the features' associations and correlations; the text and other-learner blocks by format and exercise kind. It chooses nothing.

### Step 5. Tune the models

Tunes the very basic baselines, BKT, Rasch, AFM, PFA, logistic regression and DKT by nested cross-validation on the log loss on newly worded exercises ([protocol of the report study, sections 3 to 5](../docs/REPORT_STUDY_PROTOCOL.md#3-models)). DKT's chosen setting is fitted with three seeds and the logits averaged. The language model's setting is chosen the same way among the settings its GPU runs forecast ([below](#the-language-models-forecast-files)).

### Step 6. Compare on development

Two parts ([protocol of the report study, section 6](../docs/REPORT_STUDY_PROTOCOL.md#6-comparison-on-development)):
- `final_tuning` tunes every model once more, on the 5 outer splits, for the final setting that step 8 fits;
- `compare` makes, on step 5's nested outer forecasts, the 12 Holm-adjusted primary comparisons, the secondary results and the recommendation of the rule of [protocol section 8](../docs/PROTOCOL.md#8-choosing-one-model), also run in each outer fold for the nested score of the procedure.

### Step 7. Diagnostics

For each main model: overfitting by choice and by fit, calibration, learning curves, the errors by format, exercise kind and history, the use of the text (logistic regression without block T or with shuffled texts, DKT without exercise features, the language model with shuffled texts or zero-shot), and the language model with a second seed. For the ethical risk: calibration by group and two mitigations tried on the recommended model ([protocol of the report study, sections 7 and 9](../docs/REPORT_STUDY_PROTOCOL.md#7-diagnostics-on-development)).

### Step 8. Score the test

- `forecast` fits every model at its final setting on the 571 development learners and forecasts the 143 test learners, once the language models' test forecasts are imported from their GPU runs ([large language model](large_language_model/README.md), [small language models](../other_studies/complete_study/language_models/README.md#the-test-run-of-step-8)). It saves the forecasts once with their SHA-256, before any score exists. It also saves the logistic regression and DKT fitted on every development learner, with their settings, in `data/trained_models/<model>.pkl` (the scikit-learn model, or one PyTorch state dict per DKT seed); [`InputBlocks`](../forecasting/features/input_blocks.py) rebuilds their inputs with the same setting, fitted on the development rows. The large language model's LoRA weights are in `data/trained_models/language_model/`, written by its import.
- `score` runs only once the complete study has saved its test forecasts too and both files still match their SHA-256 ([`test_forecasts.py`](../forecasting/evaluation/test_forecasts.py); [protocol of the report study, section 8](../docs/REPORT_STUDY_PROTOCOL.md#8-test)). It gives the 12 primary comparisons and the secondary results, among them the language model's second seed and the average of its two seeds.

## What each step reads and writes

Each script writes its aggregate results, with no learner-level data, to `results/report_study/<script name>/`: a JSON file with every number, its figures and, from step 2 on, a Markdown file of its tables, all linked in [RESULTS.md](RESULTS.md). Steps 5, 6 and 8 add each model's search (`search/<model>.json`), each final setting (`final_tuning/<model>.json`) and the test forecasts' SHA-256 (`test_forecasts_sha256.json`); the text vectors' summary goes to `step_04_feature_study/text_vectors_summary.json`. Learner-level tables and forecasts go to `data/`, outside Git:

| Step | Reads | Writes to `data/` |
| --- | --- | --- |
| 1 | `data/raw/schole_delivery/` | `prepared/`: first attempts, exercise texts, new-wording mask, lesson plays; the test outcomes apart |
| 2 | `data/prepared/` (the test's size only) | |
| 3 | `data/prepared/` | `forecasts/report_study/step_03_very_basic_baselines.csv.gz` |
| before 4 | The exercise texts | `text_vectors/e5.npz`, `text_vectors/frozen_qwen.npz` |
| 4 | `data/prepared/`, `data/text_vectors/` | `forecasts/report_study/step_04_feature_study.csv.gz` |
| 5 | As step 4, and the language model's forecasts | `forecasts/report_study/step_05_tune_models/<model>.csv.gz` |
| 6 | As step 5, with step 5's forecasts and summary and step 3's base rate | `forecasts/report_study/step_06_compare_on_development/final_tuning/<model>.csv.gz` |
| 7 | Step 5's forecasts and searches, step 6's recommended model, the language model's controls | |
| 8 | Step 6's final settings and comparison, the test outcomes, the language model's test forecasts; for `score`, both studies' test forecasts | `forecasts/report_study/step_08_score_the_test/test_forecasts.csv.gz`, `trained_models/` |

### The language model's forecast files

The language model is fine-tuned on GPUs; [`large_language_model/import_forecasts.py`](large_language_model/import_forecasts.py) checks its runs and writes four tables to `data/forecasts/report_study/language_model/`, read by steps 5 to 8 ([what runs and how it is saved](large_language_model/README.md)):

| File | Columns | Content |
| --- | --- | --- |
| `every_setting.csv.gz` | `split`, `activity_id`, `context_tokens`, `learning_rate`, `forecast` | Every setting of the grid on the 25 development splits |
| `controls.csv.gz` | `split`, `activity_id`, `control`, `forecast` | On the outer splits, at the chosen setting: `zero_shot`, `shuffled_texts`, `second_seed` and `fitting_rows` (the model's own fitting rows) |
| `test.csv.gz` | `activity_id`, `forecast` | The final setting, fitted on every development learner |
| `test_second_seed.csv.gz` | `activity_id`, `forecast` | The same fit with the second seed |

Both studies use the same code, so a model tuned here gives the same forecasts as in the complete study.
