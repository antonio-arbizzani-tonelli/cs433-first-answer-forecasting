# Language models of step 5, on a GPU

The three small language models of [protocol section 7](../../../docs/PROTOCOL.md#7-candidate-models) (SmolLM2-360M, Qwen2.5-0.5B and Llama 3.2 1B) are fine-tuned on the Kuma GPU cluster of EPFL (L40S GPUs, 48 GB); the rest of step 5 runs locally. This folder packs the data the models need, fits them on the cluster and brings the forecasts back, to be scored like any other family's. The commands, in order, are in the [run instructions](kuma/kuma_run_instructions.md).

**A reader cannot rerun the GPU runs or the imports:** the encryption keys are not shared. The imported forecasts are in the data archive ([Data, section 8](../../../docs/DATA.md#8-get-the-data)).

## What leaves the local machine

Only the fields the models read, of development rows only in step 5 ([Data, section 9](../../../docs/DATA.md#9-data-sent-to-the-gpu-cluster)). [`prepare_language_model_package.py`](../../../report_study/large_language_model/prepare_language_model_package.py) encrypts the package with a random key (Fernet: AES with an authentication code); the forecasts come back encrypted with the same key, which on the cluster sits only in a file that only the user can read, never in the bundle, a script or a log. The cluster computes no score.

## The recipe

[`train_language_model.py`](../../../report_study/large_language_model/train_language_model.py), shared with the report study's [large language model](#the-large-language-model-of-the-report-study), fits one model on every split of a package with the fixed recipe of [protocol section 7](../../../docs/PROTOCOL.md#7-candidate-models), read from [`analysis_settings.py`](../../../analysis_settings.py). The prompt lists the learner's earlier exercises, most recent first, dropping the oldest beyond 512 tokens; training uses the loss of the one next token; the forecast is the softmax over " correct" and " wrong". Two points matter in the code:

- **Output layer in float32**, the rest in half precision: in half precision it would round the two scores to steps of up to 0.125 ([Changes](../../../docs/CHANGES.md#language-models-fixes-and-secondary-runs-before-any-language-model-forecast-came-back)).
- **Qwen2.5-0.5B is fitted on its last two blocks and its output head** (the other two with LoRA), and its head is tied to the input embeddings, so training the head trains them too.

## Controls and secondary runs

Two controls run with each main run, on the 5 outer splits: **zero-shot** (the pretrained model, untrained) and **shuffled texts** (every exercise text replaced by another's). The secondary runs ask whether the recipe, above all its short prompt, held the models back ([protocol section 7](../../../docs/PROTOCOL.md#7-candidate-models)). They run on the outer splits only, choose nothing, and change only the prompt length or the seed:

| Run | Models | Prompt (tokens) | Seed | Kinds |
| --- | --- | ---: | ---: | --- |
| `context_512` | all 3 | 512 | 2027 | trained, zero-shot |
| `context_1024` | Qwen2.5-0.5B | 1,024 | 2027 | trained, zero-shot |
| `context_2048` | all 3 | 2,048 | 2027 | trained, zero-shot |
| `context_4096` | Qwen2.5-0.5B | 4,096 | 2027 | trained, zero-shot, shuffled texts |
| `context_8192` | Qwen2.5-0.5B | 8,192 | 2027 | trained, zero-shot |
| `seed_3027`, `seed_4027` | all 3 | 512 | 3027, 4027 | trained |

`context_512` reruns the main recipe: it measures how far a rerun moves the result and is the reference of the longer prompts. Every trained secondary fit also forecasts its own fitting rows. [`step_05_language_models_secondary_runs.py`](../step_05_language_models_secondary_runs.py) analyses the runs; the findings are in the [results of step 5](../RESULTS.md#step-5-tune-the-model-families).

## How the pieces fit

| File | Runs on | What it does |
| --- | --- | --- |
| [`prepare_language_model_package.py`](../../../report_study/large_language_model/prepare_language_model_package.py) | local | Writes the encrypted package and its key; with `test`, the test package |
| [`kuma/prepare_kuma_bundle.py`](kuma/prepare_kuma_bundle.py) | local | Writes the bundle: package, scripts, and the secondary runs, task list and model revisions from `analysis_settings.py`; no key |
| [`train_language_model.py`](../../../report_study/large_language_model/train_language_model.py) | cluster | The main run of one model: 25 splits and two controls, 35 parts |
| [`kuma/run_secondary_task.py`](kuma/run_secondary_task.py) | cluster | One secondary task (run, model, outer split), with the training script's functions |
| [`kuma/submit.sh`](kuma/submit.sh), the `.sbatch` files, [`kuma/kuma_settings.sh`](kuma/kuma_settings.sh), [`kuma/setup_environment.sh`](kuma/setup_environment.sh) | cluster | Submit the main, secondary and test runs; shared settings; environment and weights of the small models |
| [`kuma/pack_results.py`](kuma/pack_results.py) | cluster | Packs the finished secondary tasks into one encrypted file |
| [`import_language_model_forecasts.py`](import_language_model_forecasts.py) | local | Decrypts and checks a main run (with `test`, a test run) and stores it where step 5 (step 8) reads it |
| [`kuma/import_from_kuma.py`](kuma/import_from_kuma.py) | local | Decrypts the secondary runs for their analysis |
| [`history_in_prompt.py`](history_in_prompt.py) | local | Earlier exercises shown by prompt length; reads no forecast. Needs the Qwen2.5-0.5B tokenizer that [`compute_text_vectors.py`](../../../report_study/compute_text_vectors.py) downloads (internet) |

Package → bundle → runs on the cluster → encrypted forecasts → import with checks → [`step_05_tune_model_families.py`](../step_05_tune_model_families.py) → the rule of step 6, which waits for the main runs only.

- **Bundle layout only:** the cluster scripts find `train_language_model.py`, `kuma/secondary_runs.json`, `kuma/tasks.txt` and `kuma/model_revisions.json` where the bundle puts them, so they run from the unzipped bundle, not from the repository.
- **One job per main run** (its 35 parts in sequence on one GPU) and **one array task per secondary task**, so many run in parallel and a failure costs one task.
- **Resuming:** every finished split is written at once and skipped on resubmission; the seed is set before each fit, so a resumed run fits like an uninterrupted one.
- **Out of memory:** a secondary fit restarts with half-size micro-batches, accumulating gradients to the same effective batch of 16.
- **Logs** record the model revision, GPU, library versions, time of every part and, for secondary runs, peak GPU memory; they come back to [`results/.../language_models/`](../../../results/other_studies/complete_study/step_05_tune_model_families/language_models/).
- **Checks at import** (main and test runs): a split without exactly one forecast per scored row, or a forecast that is not a probability, stops the import, so a stopped job or a diverged fit cannot enter the choice. A test import also stops if the file holds no test run.

## The large language model of the report study

The report study's Qwen4-35B-A3B uses the same package, prompt, fit and forecast, with its own recipe and runs ([`report_study/large_language_model/`](../../../report_study/large_language_model/README.md)). It runs in 4 bits ([Changes](../../../docs/CHANGES.md#the-language-models-precision-before-its-first-forecast)) with its layers spread over several GPUs of one job; `last_scores` in `train_language_model.py` therefore moves the last hidden state to the output layer's GPU before the float32 product, so the forecasts are the same as on one GPU.

## The test run of step 8

Only when step 8 runs ([protocol section 9](../../../docs/PROTOCOL.md#9-test)): each language model is fitted once more, with the same recipe, on every development row, and forecasts the test rows. `prepare_language_model_package.py test` writes that one split, with development and test rows ([Data, section 9](../../../docs/DATA.md#9-data-sent-to-the-gpu-cluster)), under its own key, `data/gpu_exchange/test_key.txt`, so the step-5 key never unlocks a test outcome. Run and import: [section 5 of the run instructions](kuma/kuma_run_instructions.md#5-the-test-run-of-step-8); the forecasts land where [`step_08_score_the_test.py`](../step_08_score_the_test.py) reads them.
