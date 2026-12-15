# Other studies

This folder holds the complete study, which goes further than the report has room for and is cited in its appendix. The report study needs nothing from here, except that the report's appendix on the 20 families reads this study's result files, and the report study's step 8 waits for this study's test forecasts, since the test is opened once for both ([protocol section 9](../docs/PROTOCOL.md#9-test)).

## The complete study

[`complete_study/`](complete_study/) asks which of 20 model families the tutor should use: the very basic baselines; BKT, Rasch, AFM and PFA; logistic regression, gradient-boosted trees and an MLP on the input blocks; matrix factorization and a hierarchical item-response model; six sequence models (DKT, SAKT, simpleKT, AKT, EERNN, EKT); three small fine-tuned language models (SmolLM2-360M, Qwen2.5-0.5B, Llama 3.2 1B); and the average of the two best families. Every family is tuned by nested cross-validation, and one is chosen by a rule fixed in advance, run inside each outer fold so that the whole procedure gets an honest score ([protocol sections 7 and 8](../docs/PROTOCOL.md#7-candidate-models)).

It shares steps 1 to 4 with the report study, whose main models were fixed after this study's step 5 ([README](../README.md#what-is-in-this-repository)). **In short, logistic regression is chosen**: findings in [complete_study/RESULTS.md](complete_study/RESULTS.md), result files in [`results/other_studies/complete_study/`](../results/other_studies/complete_study/).

The families the report study does not use have their code in [`complete_study/models/`](complete_study/models/): matrix factorization, the hierarchical model, gradient-boosted trees, the MLP, and SAKT, simpleKT, AKT, EERNN and EKT, which reuse DKT's training loop. [`model_families.py`](complete_study/model_families.py) adds them to the report study's families.

| Step | Script | What it does | Runs on, time |
| --- | --- | --- | --- |
| 5 | [`step_05_tune_model_families.py`](complete_study/step_05_tune_model_families.py) | Tunes every family on the inner splits, scores it on the outer fold | CPU, hours |
| 5 | [`language_models/`](complete_study/language_models/README.md) | Fine-tunes the small language models and imports their forecasts | GPU |
| 5 | [`step_05_tune_model_families_secondary_analyses.py`](complete_study/step_05_tune_model_families_secondary_analyses.py), [`step_05_language_models_secondary_runs.py`](complete_study/step_05_language_models_secondary_runs.py) | Secondary analyses and the language models' controls and secondary runs; they choose nothing | CPU |
| 6 | [`step_06_choose_one_model.py`](complete_study/step_06_choose_one_model.py) | Final tuning on the outer splits (`tune`), then the rule and the Holm-adjusted comparisons (`choose`) | CPU, about two hours |
| 7 | [`step_07_checks_on_development.py`](complete_study/step_07_checks_on_development.py) | The checks of [protocol section 10](../docs/PROTOCOL.md#10-checks-on-development-secondary) on the final model | CPU, hours |
| 8 | [`step_08_score_the_test.py`](complete_study/step_08_score_the_test.py) | The test, scored once ([protocol section 9](../docs/PROTOCOL.md#9-test)) | CPU, minutes (after the small models' GPU test run, already in the archive) |

Times in the table are from scratch; with the data archive, steps 5 to 7 take about ten minutes.

### Run it

After the report study's steps 1 to 4:

```powershell
python other_studies/complete_study/run_complete_study.py
```

This runs steps 5 to 7; `run_complete_study.py 6` runs one step. With the data archive, steps 5 and 6 find the saved forecasts and tune nothing again. The long steps can run one family per command, several at once:
- **Step 5**: `python other_studies/complete_study/step_05_tune_model_families.py logistic` first (the other families take its text settings), then one command per family, then no name for the summary. A family with forecasts in `data/forecasts/other_studies/complete_study/step_05_tune_model_families/` is not tuned again. The language models run on a GPU first.
- **Step 6**: `step_06_choose_one_model.py tune <family>` (`logistic` first; no name for every family still missing), then, after the small language models' main runs, `step_06_choose_one_model.py choose`.
- **Step 7**: `step_07_checks_on_development.py repeated_splits <family>` for the stability fits: every CPU family refitted at its final setting, without re-tuning, on 10 new draws of the 5 folds (50 fits; the language models are left out, [Changes](../docs/CHANGES.md#details-of-the-checks-of-protocol-section-10-before-they-ran)); then no argument for every check.
- **Step 8** runs only when named (`run_complete_study.py 8`). It saves the test forecasts once, after the language models' own GPU test run ([`language_models/`](complete_study/language_models/README.md#the-test-run-of-step-8)), and scores them once the report study has saved its own; command order: [report study's README](../report_study/README.md#run-it) (also [README](../README.md#reproduce)).

## Also here

- **The small language models on a GPU** ([`language_models/`](complete_study/language_models/README.md)): what is sent to the cluster, the fixed recipe, the controls and secondary runs, and the run instructions on the Kuma GPU cluster of EPFL (L40S GPUs, 48 GB). They use the large language model's package, prompt and fit ([`train_language_model.py`](../report_study/large_language_model/train_language_model.py)).
