# Forecasting first answers to newly worded exercises

Scholé's AI tutor teaches short online lessons and generates the exercises it shows each learner. Before showing one, it would like **the probability that this learner's first answer earns full credit**, to offer help before a likely failure or pick an exercise of suitable difficulty. Most learner models estimate an exercise's difficulty from earlier answers to it; here about 80% of first answers are to exercises with wording no earlier learner saw, so a forecast can rely only on the learner's past answers, the kind of exercise and its text.

## Quick review

[Read the report](report/report.pdf) · [Check the main results](report_study/RESULTS.md) · [Review the protocol](docs/REPORT_STUDY_PROTOCOL.md) · [Compare 20 model families](other_studies/complete_study/RESULTS.md) · [Reproduce the study](#reproduce)

## The question

The question has two levels ([protocol of the report study, section 1](docs/REPORT_STUDY_PROTOCOL.md#1-question)):
- **Main question: newly worded exercises.** How well can a first answer be forecast for an exercise with no near-identical earlier exercise answered by the training learners or by the same learner? This is both the common (~80%) and the hard case, so every choice of model and setting is made on these answers.
- **Use question: all exercises.** Newly worded exercises and near matches (~20%) combined. Because the tutor must forecast every exercise it shows, a model chosen for newly worded exercises must not do worse on all exercises; this serves as a constraint, reported everywhere.

Forecasts are scored by log loss (lower is better; always predicting 50% gives 0.693) on learners the model never saw, by nested cross-validation; the criterion was fixed before any model was scored and is never changed. Key terms used below (full glossary in [all terms](docs/PROTOCOL.md#names)):
- **newly worded / near match**: an exercise whose text is not / is almost identical to one answered by the training learners or seen earlier by the same learner ([Data, section 5](docs/DATA.md#5-new-wording));
- **format rate**: the share of full credit of the exercise's format on the training answers, the baseline to beat (labeled "very basic baseline" in the result files);
- **outer / inner splits**: the 571 development learners (80%) are split into 5 folds. Each of the 5 outer splits trains on 4 folds and scores the held-out one; inside each, 4 inner splits train on 3 of those 4 folds and score the 4th to choose settings, so the score of a held-out fold is never used to choose its own settings. That makes 20 inner splits and 25 development splits in total; the test is one more separate split (the remaining 143 learners, 20%), scored once after refitting on all development learners;
- **the rule**: models are checked in order of complexity on each outer fold's inner splits (and on the 5 outer splits for the final setting); a more complex model replaces the *current choice* (first the best very basic baseline) only if it lowers log loss on newly worded exercises by at least 0.002 with a 95% interval below 0 (new minus current), without raising log loss on all exercises by more than 0.001;
- **clear**: a difference whose 95% learner-bootstrap interval excludes 0; for the 12 primary comparisons (each of the three main models against the format rate and against each other, on newly worded and on all exercises), it also requires a Holm-adjusted p below 0.05, which keeps the chance of any false finding among the 12 at 5%;
- **protocol and file names**: this README follows the report's terminology; a few internal protocol documents and result files retain earlier labels, matched to the report's terms in [Names](docs/PROTOCOL.md#names).

## What is in this repository

The [report study](report_study/README.md) compares three models, each standing for one idea of what predicts a first answer: a regularized logistic regression on summaries of the learner and the exercise, a sequence model (DKT, averaged over three seeds), and a fine-tuned large language model that reads the text.

[`other_studies/`](other_studies/README.md) holds the *complete study* of 20 model families, cited in the report's appendix; it shares the data, folds, scores, inputs, tuning rules and steps 1 to 4 with the report study. The report's appendix reads its results, and running step 8 from scratch waits for its test forecasts.

**Two studies, one protocol.** The complete study chooses among 20 families, each tuned by one shared set of rules. The report study gives three models, one per idea, the same careful tuning, seeds and diagnostics, which a 20-family comparison cannot ([its protocol](docs/REPORT_STUDY_PROTOCOL.md)). Both number their steps 1 to 8: steps 1 to 4 (data, description, simple baselines, feature study) are the same scripts, in `report_study/`; steps 5 to 8 (tuning, comparison, diagnostics or checks, test) are separate scripts in each study's folder. Sections 1 to 7 of the [shared protocol](docs/PROTOCOL.md) apply to both studies. Of sections 8 to 11, the report study keeps the rule of section 8, the single opening of the test (section 9) and the ethical criterion (section 11), and replaces the complete study's comparisons, test comparisons and checks with its own ([its protocol, sections 6 to 9](docs/REPORT_STUDY_PROTOCOL.md#6-comparison-on-development)).

The report study's three models were fixed after the complete study had scored its families by cross-validation, and before any test outcome was read. Only their test scores are therefore free of that wider comparison. The test was opened once, for both studies ([protocol, section 9](docs/PROTOCOL.md#9-test)). Every choice was written in a protocol before the step that uses it; every later change is listed with its reason in [Changes](docs/CHANGES.md).

## Findings

Unless noted, numbers below are **log loss on newly worded exercises**, with 95% learner-bootstrap intervals (differences computed on unrounded values). Compiled report: [`report/report.pdf`](report/report.pdf); full tables: [all results](report_study/RESULTS.md).
- **A simple model is enough.** On development, the fine-tuned 35-billion-parameter language model has a log loss 0.006 lower than logistic regression's, but the difference is not clear (logistic regression minus language model: +0.006, 95% interval −0.001 to 0.013; Holm-adjusted p = 0.18), at a cost of about 2.5 hours on four A100 GPUs per fit at 2,048 tokens against seconds on a laptop; the pre-specified rule recommends logistic regression in every fold ([step 6](report_study/RESULTS.md#step-6-compare-on-development)).
- **It holds on new learners.** On the 143 held-out test learners, logistic regression is 0.022 below the format rate (borderline: Holm-adjusted p = 0.048), as on development (0.021), and raises the AUC from 0.61 to 0.68 ([step 8](report_study/RESULTS.md#step-8-score-the-test)). It is the only one of the three models to clearly beat the format rate on newly worded test answers.
- **Learner history contributes most.** On newly worded exercises, adding history last lowers log loss by 0.021. Adding text embeddings directly to history and exercise structure changes log loss by 0.000 (95% interval −0.003 to +0.004). Using text to retrieve other learners' answers to similar exercises then lowers it by 0.004 ([step 4](report_study/RESULTS.md#step-4-feature-study)). Shuffling exercise texts raises log loss by 0.005 for logistic regression and 0.030 for the language model. This also disrupts cues such as length and format ([step 7](report_study/RESULTS.md#step-7-diagnostics)). On a learner's first three answers, no model clearly beats the format rate ([step 5](report_study/RESULTS.md#step-5-tune-the-reference-and-main-models)).

## Reproduce

Everything except the language-model fits runs on a laptop CPU. The language models' GPU runs are in the data archive; they cannot be redone without the encryption keys, which are not shared. The commands are the same in PowerShell and bash (shell-specific lines are noted).

1. **Install** Python 3.13 and the pinned libraries in a virtual environment:

   ```powershell
   python -m venv .venv
   .venv\Scripts\activate          # bash: source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

   On Windows, if `python` opens the Microsoft Store, use `py -3.13` instead (on Linux/macOS, `python3`).

2. **Get the data.** The data archive (`first_answers_data.zip`, about 358 MB, 422 files) is shared only with readers covered by Scholé's research NDA, who receive the archive or its address from the authors; its content is in [Data, section 8](docs/DATA.md#8-get-the-data). Trained model checkpoints (logistic regression, DKT, and the language model's LoRA weights) are included in the archive under `data/trained_models/`, outside Git because they derive from learner data. Give `fetch` the file or the URL:

   ```powershell
   python data_archive.py fetch path/to/first_answers_data.zip
   ```

   This checks its SHA-256 against [`data_archive.json`](data_archive.json) and unpacks it into `data/` (`raw/schole_delivery/`, `prepared/`, `text_vectors/`, `forecasts/`, `trained_models/`, `gpu_exchange/large_language_model_runs/`); nothing has to be moved by hand. When `data_archive.json` gives an address, `fetch` with no argument downloads from it. Without the archive, you can still read all committed tables and figures in `results/`, inspect the code, and recompile `report/report.pdf` with `latexmk`.

3. **Run** the report study, steps 1 to 7 (about ten minutes with the archive; timings per step in the [report study's README](report_study/README.md#run-it)):

   ```powershell
   python run_report_study.py
   ```

   Each step rewrites its results in `results/report_study/<step>/` (JSON, Markdown tables, figures) and its files in `data/`. With the archive unpacked, steps 5 and 6 load the saved forecasts and refit nothing.

4. **Score the test set.** Step 8 only runs when explicitly named:

   ```powershell
   python run_report_study.py 8
   ```

   With the archive, the test forecasts for both studies are saved and their SHA-256 checksums are committed (`results/report_study/step_08_score_the_test/` and `results/other_studies/complete_study/step_08_score_the_test/`), so this command only recomputes its study's scores from them, refitting nothing, and the run order does not matter.

5. **Complete study** (optional for the report; steps 5 to 7 take about ten minutes with the archive, see [Other studies](other_studies/README.md)):

   ```powershell
   python other_studies/complete_study/run_complete_study.py
   python other_studies/complete_study/run_complete_study.py 8
   ```

6. **Build the report** (optional; needs a LaTeX distribution, such as MiKTeX or TeX Live):

   ```powershell
   python run_report_study.py report
   ```

   This regenerates the figures and tables from `results/` and compiles `report/report.pdf`; the rebuilt PDF differs from the committed one only in its embedded build date. Because the generated figures and tables are committed, running `latexmk -pdf report.tex` inside `report/` also compiles the PDF without Python.

### Notes on determinism and running from scratch

- **Byte-for-byte reproducibility:** rerunning a step produces the same numbers and identical compressed tables. On Windows, the results match byte for byte (`git status results/` shows no change); on Linux/macOS, only line endings may differ (`git diff --ignore-cr-at-eol results/` shows none). The one exception is the fit timings recorded by the complete study's secondary analyses, which vary across machines.
- **Threading:** every step runs with two BLAS/OpenMP threads (and one thread for PyTorch models), matching how the committed results were generated; changing the thread count can alter the last digits of some forecasts. `run_report_study.py` sets this automatically. To run an individual step script on its own, set the environment variables first: PowerShell `$env:OMP_NUM_THREADS=2; $env:MKL_NUM_THREADS=2; $env:OPENBLAS_NUM_THREADS=2`, bash `export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`.
- **Running step 8 from scratch:** each study generates its test forecasts only if neither the forecasts nor their SHA-256 checksum have been saved. Both studies must save their forecasts before either can compute test scores. The submitted repository already contains the checksums, so reproducing the reported scores requires the forecasts from the data archive. Starting from scratch, run them in the order documented in the [report study's README](report_study/README.md#run-it): the report study's forecasts, the complete study's forecasts and scores, then the report study's scores.

## Repository map

| Path | Content |
| --- | --- |
| [`report_study/`](report_study/README.md) | The report study's steps 1 to 8 and its [results](report_study/RESULTS.md) |
| [`report_study/large_language_model/`](report_study/large_language_model/README.md) | The large language model: prompt and fit, scripts that build the encrypted package for the GPUs, GPU code (readable copies; the files as they ran are in the data archive, their SHA-256 in the run configurations), import of its forecasts |
| [`report/`](report/README.md) | The report in LaTeX and the scripts that draw its figures and tables from `results/` |
| [`forecasting/`](forecasting/) | The code the steps share, below |
| [`docs/`](docs/) | [Protocol of the report study](docs/REPORT_STUDY_PROTOCOL.md), [shared protocol](docs/PROTOCOL.md) (data, scores, inputs, tuning rules, test), [data](docs/DATA.md), [changes](docs/CHANGES.md) |
| [`analysis_settings.py`](analysis_settings.py) | Every seed, grid and rule of the protocols |
| [`run_report_study.py`](run_report_study.py) | Runs the report study's steps in order, step 8 and the report when named |
| [`results/`](results/) | Aggregate results per study and step, no learner-level data |
| `data/` | Learner-level data, outside Git; [`data_archive.py`](data_archive.py) packs and fetches it, [`data_archive.json`](data_archive.json) records its size and SHA-256 |
| [`requirements.txt`](requirements.txt) | The pinned libraries of every step run locally |
| [`other_studies/`](other_studies/README.md) | The complete study of 20 model families: its own models, steps 5 to 8, [results](other_studies/complete_study/RESULTS.md), small language models (run on a GPU cluster) |

**Shared code, [`forecasting/`](forecasting/)**

| Module | What it does |
| --- | --- |
| [`paths.py`](forecasting/paths.py) | Every folder and file the steps read and write |
| [`data/`](forecasting/data/) | The tutor's log to first answers and grades; learner groups and splits by learner (`splits.py`); newly worded classification |
| [`features/`](forecasting/features/) | The five input blocks H, S, T, R, L (`input_blocks.py`), each fitted on a split's training rows |
| [`models/`](forecasting/models/) | The report study's models: simple baselines, BKT, Rasch, AFM and PFA, logistic regression (`logistic_regression.py`), DKT (`dkt.py`); their registry (`families.py`, `report_models.py`); nested tuning (`tuning.py`) |
| [`evaluation/`](forecasting/evaluation/) | Scores, learner bootstrap and Holm (`scores.py`), the rule (`choice_rule.py`), comparisons and tables, the test lock (`test_forecasts.py`) |

Libraries and their references: [protocol](docs/PROTOCOL.md#software); versions in [`requirements.txt`](requirements.txt) and, for the large language model's GPU jobs, [`requirements_gpu.txt`](report_study/large_language_model/gpu_code/requirements_gpu.txt).
