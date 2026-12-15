# The large language model

Qwen4-35B-A3B, the report study's third main model ([report study protocol, section 5](../../docs/REPORT_STUDY_PROTOCOL.md#5-the-main-models-in-detail)), fine-tuned on EPFL's RCP cluster (four A100 40 GB GPUs per job). This page fixes what runs on the GPUs and how each result is saved. It also describes how [`import_forecasts.py`](import_forecasts.py) checks the results and turns them into the four tables that steps 5 to 8 read ([report study's README](../README.md#the-language-models-forecast-files)). The GPUs only fit and forecast; every choice and every score is computed locally, with the code of the other models.

- **GPU code:** [`gpu_code/`](gpu_code/README.md), with the commands of each stage and how its files relate to those that ran (in the data archive). Log of the runs (configurations, times, GPUs, library versions): [`runs.json`](../../results/report_study/large_language_model/runs.json).
- **Prompt, fit and forecast:** [`train_language_model.py`](train_language_model.py), shared with the complete study's [small language models](../../other_studies/complete_study/language_models/README.md).
  - The outer, control and test fits ran this file byte for byte (SHA-256 in [`gpu_code/pinned_run_settings.json`](gpu_code/pinned_run_settings.json)); the inner fits ran an equivalent copy ([`gpu_code/`](gpu_code/README.md)).
  - The file is never edited, so its quirks are documented, not fixed: its docstring and `main` describe the small models' runs, and the large model uses only its package, prompt, fit and forecast functions.
- **Not rerunnable by a reader:** the keys are not shared, so neither the GPU runs nor the import can be redone; the import's output tables are in the data archive ([Data, section 8](../../docs/DATA.md#8-get-the-data)).

## Inputs

- **The package**, `data/gpu_exchange/language_model_inputs.bin`, written by [`prepare_language_model_package.py`](prepare_language_model_package.py) and encrypted with `data/gpu_exchange/key.txt`: the development rows, with the fields of [Data, section 9](../../docs/DATA.md#9-data-sent-to-the-gpu-cluster), and the 25 splits; a split fits on the rows of its `fitting_folds` and forecasts those of its `scored_fold`.
- **The recipe**, `LARGE_LANGUAGE_MODEL` and `LARGE_LANGUAGE_MODEL_GRID` in [`analysis_settings.py`](../../analysis_settings.py):
  - the model at its fixed revision, weights in 4 bits (NF4, computation in bfloat16), spread over the 4 GPUs of one job;
  - LoRA with rank 16, alpha 16 and no dropout on every linear layer of the attention blocks; gradient checkpointing;
  - from `train_language_model.py`: one epoch, weight decay 0.01, effective batch 16 (micro-batches of 8 at 512 tokens and of 4 at 2,048, gradients accumulated), the seed set before each fit, and the forecast as the probability of " correct" against " wrong" from float32 scores at the last position;
  - the grid: prompts of 512 or 2,048 tokens, learning rate 2·10⁻⁴ or 10⁻⁴.

## What runs

| Runs | Condition | Splits | Settings | Number | Needs |
| --- | --- | --- | --- | ---: | --- |
| Inner fits | `trained` | the 20 inner splits | all 4 | 80 fits | nothing |
| Outer fits | `trained` and `fitting_rows` | the 5 outer splits | all 4 | 20 fits | nothing |
| Zero-shot | `zero_shot` | the 5 outer splits | the chosen prompt length, 2048 tokens in every fold | 5 forecasts | that fold's 16 inner fits (4 inner splits × 4 settings) |
| Shuffled texts | `shuffled_texts` | each outer split | the setting chosen in its fold | 5 fits | that fold's 16 inner fits |
| Second seed | `second_seed` | each outer split | the setting chosen in its fold | 5 fits | that fold's 16 inner fits |
| Test | `trained` and `second_seed` | `test` | the final setting | 2 fits | step 8 |

- **Every setting on the outer splits:** step 5 scores each fold at its chosen setting and step 6 chooses the final setting on the 5 outer splits, as for the other models: both need all 4 settings there, so the outer fits wait for no choice.
- **Fitting rows:** each outer fit forecasts its scored rows as the inner fits do, then, in a second call, its own fitting rows, saved as a second part; the gap measures overfitting by fit (step 7).
- **Controls**, on the outer splits ([report study protocol, section 5](../../docs/REPORT_STUDY_PROTOCOL.md#5-the-main-models-in-detail)):
  - zero-shot: the same prompts with no LoRA and no fit;
  - shuffled texts: the same fit with the exercise texts shuffled among exercises (`shuffled_texts` of `train_language_model.py`, with the recipe's seed) in fitting and forecast prompts;
  - second seed: the same fit with the seed 2028 instead of 2027; it measures how much the seed moves the model (step 7) and chooses nothing.
- **The choices** are made locally: `import_forecasts.py choose` prints the setting chosen in each fold whose inner fits are all in, and the final setting once the outer fits are.
- **The test**, only when step 8 runs ([report study's README](../README.md#step-8-score-the-test)): `prepare_language_model_package.py test` writes `language_model_test_inputs.bin` under its own key, `test_key.txt`, with one split, `test`, that fits on every development row and forecasts the test rows. `trained` and `second_seed` run on it at the final setting, as two fits: the main model, and the second seed of the two-seed average, as on development. The import decrypts the first seed's LoRA weights to `data/trained_models/language_model/` (PEFT's `adapter_config.json` and `adapter_model.safetensors`, to load on the base model at its pinned revision): step 8's trained model, in the data archive.
- **One process per part**, so a failure costs one part. A finished part is written at once, atomically; a resumed job checks it and skips it.

## How each result is saved

**Parts.** One file per part, `parts/<condition>/<split>.bin`, inside one folder per setting (for example `context_2048_lr_0.0001/parts/trained/outer_fold_3.bin`). The import takes condition, split and setting from the file's content; the setting folder's name only helps reading. A part is the JSON object below, compressed with gzip and encrypted with the package's key (Fernet):

| Field | Content |
| --- | --- |
| `signature` | SHA-256 of the part's configuration (below) |
| `part` | `[condition, split]` |
| `forecast` | CSV text, header `activity_id,forecast`, one line per row of the part (the scored fold, or for `fitting_rows` the fitting folds) in the package's order, probabilities with 6 decimals |
| `diagnostics` | Seconds, GPU names, peak GPU memory per device, the LoRA target layers, library versions |
| `answer_tokens` | The token ids of the two answer words |

**Configurations.** `signatures/<signature>.json`, in plain JSON, holds the configuration whose `sha256(json.dumps(configuration, sort_keys=True))` is the signature (the inner stage does not write this file: see [`gpu_code/`](gpu_code/README.md#running-each-stage)). It holds no learner data: `input` (SHA-256 of the package file); `model` and `revision`; `recipe` (`context_tokens`, `learning_rate`, `micro_batch`, `effective_batch`, `weight_decay`, `epochs`, `seed`, `answer_words`); `lora_rank`, `lora_alpha`; `device_map` (SHA-256 of the placement of the layers on the GPUs); and the SHA-256 of each code file that ran.

The parts of the test run are encrypted with the test key and kept in a folder of their own.

## Import

Locally (on a CPU), with the returned folder (`RUNS_FOLDER`) anywhere, and the keys:

```powershell
python report_study/large_language_model/import_forecasts.py choose RUNS_FOLDER
python report_study/large_language_model/import_forecasts.py development RUNS_FOLDER
python report_study/large_language_model/import_forecasts.py test TEST_RUNS_FOLDER
```

- `choose` writes nothing; it prints the chosen settings, which the shuffled-texts, second-seed and test runs need.
- `development` writes `every_setting.csv.gz` once the 4 settings are in on the 25 splits, and `controls.csv.gz` with each control that is in on all 5 folds at the fold's chosen setting; run again as controls come back, it adds them.
- `test`, only when step 8 runs and while the report study's test forecasts are not yet saved, writes `test.csv.gz` from the run at the final setting, `test_second_seed.csv.gz` from the run with the second seed, and the LoRA weights.

The import stops at any part whose configuration does not hash to its signature or does not name the package sent, the model's revision and the recipe of `analysis_settings.py`, or whose forecast is not one probability for each of its rows in the package's order; two different forecasts of the same part also stop it. The tables go to `data/forecasts/report_study/language_model/`, and the log of the runs (no forecast) to [`runs.json`](../../results/report_study/large_language_model/runs.json).
