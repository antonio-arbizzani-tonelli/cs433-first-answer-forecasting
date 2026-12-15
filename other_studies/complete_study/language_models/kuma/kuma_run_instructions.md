# Language models on Kuma

How to run the three small language models on the Kuma cluster of EPFL (L40S GPUs, 48 GB), from the bundle written by [`prepare_kuma_bundle.py`](prepare_kuma_bundle.py). What the runs do and why is in the [language models' README](../README.md). Nothing here computes a score: the forecasts come back encrypted and are scored locally.

## 1. What runs

**Main runs:** one job per model, on one GPU. [`train_language_model.py`](../../../../report_study/large_language_model/train_language_model.py) fits the model on the 25 development splits with the fixed recipe (512-token prompt, seed 2027) and runs the two controls (shuffled texts, zero-shot) on the 5 outer splits: 35 parts in all. The run logs record the seconds of every part.

**Secondary runs:** on the 5 outer splits only, one array task per line of `kuma/tasks.txt` (75 lines: run, model, outer split), each on one GPU. They choose nothing; the runs are listed in the [README](../README.md#controls-and-secondary-runs).

| Job | Time limit | Writes to |
| --- | --- | --- |
| Main run (`kuma/kuma_main_run.sbatch`) | 24 hours | `~/cs433_kuma/main_runs/<model>/` and, at the end, `main_runs/<model>_forecasts.bin` |
| Secondary task (`kuma/kuma_job_array.sbatch`) | 8 hours | `~/cs433_kuma/output/<run>/<model>/` |
| Test run (`kuma/kuma_main_run.sbatch` with `TEST_RUN=1`) | 24 hours | `~/cs433_kuma/test_runs/<model>_forecasts.bin` |

Slurm logs go to `~/cs433_kuma/slurm_logs/`. Every job uses the account, QOS (`normal`, jobs up to 3 days) and partition (`l40s`) of `kuma/kuma_settings.sh`.

## 2. Set up (login node, once)

1. Locally, run in order:

   ```powershell
   .venv\Scripts\python.exe report_study\large_language_model\prepare_language_model_package.py
   .venv\Scripts\python.exe other_studies\complete_study\language_models\kuma\prepare_kuma_bundle.py
   ```

   Copy `data/gpu_exchange/kuma_bundle.zip` to Kuma and unzip it into `~/cs433_kuma` (the `WORK_DIR` of `kuma/kuma_settings.sh`). Run every command below from that folder.
2. Write the key of `data/gpu_exchange/key.txt` in `~/.cs433_exchange_key`, then `chmod 600 ~/.cs433_exchange_key`. Never put it in the bundle, a script or a log.
3. In `kuma/kuma_settings.sh`, set `ACCOUNT` (find it with `sacctmgr show associations user=$USER format=account%30`). `MAX_PARALLEL_GPUS` (4 by default) caps the GPUs the secondary runs use at once; lower it while other jobs of the user need GPUs.
4. Llama 3.2 needs a Hugging Face login (`hf auth login`) with an account that accepted its licence. The user does this with their own token.
5. `bash kuma/setup_environment.sh` creates the Python environment `~/cs433_kuma_venv` and downloads the three models at the revisions of `kuma/model_revisions.json` into `~/cs433_kuma/huggingface`. The jobs then run offline.

## 3. Run

```bash
bash kuma/submit.sh main      # the 3 main runs
bash kuma/submit.sh all       # the 75 secondary tasks, at most MAX_PARALLEL_GPUS at once
bash kuma/submit.sh 0-29      # only these lines of kuma/tasks.txt (0-based)
```

Follow the jobs with `squeue -u $USER` and the files in `slurm_logs/`.

Submitting again never redoes finished work: every finished split is kept and skipped.
- A failed secondary task: submit its line again, for example `bash kuma/submit.sh 12-12`.
- A main run stopped by its time limit: submit that model again,

  ```bash
  source kuma/kuma_settings.sh
  sbatch --account="$ACCOUNT" --qos="$QOS" --partition="$PARTITION" --export=ALL,MODEL=<model> kuma/kuma_main_run.sbatch
  ```

  with `<model>` one of `smollm2_360m`, `qwen2_5_0_5b`, `llama_3_2_1b`.

## 4. Bring the forecasts back

1. The main runs: `~/cs433_kuma/main_runs/<model>_forecasts.bin`, one per model.
2. The secondary runs: pack them into `~/cs433_kuma/output/secondary_language_model_forecasts.bin`. The script prints, for each run and model, how many of the 5 outer splits finished, and lists the unfinished tasks; it packs what is finished.

   ```bash
   source ~/cs433_kuma_venv/bin/activate
   EXCHANGE_KEY="$(cat ~/.cs433_exchange_key)" python kuma/pack_results.py ~/cs433_kuma/output
   ```

3. Copy only these four encrypted files back to the local repository, into `data/gpu_exchange/`. The folders `main_runs/<model>/` and `output/<run>/` hold the same forecasts unencrypted and stay on Kuma. Then, locally:

   ```powershell
   .venv\Scripts\python.exe other_studies\complete_study\language_models\import_language_model_forecasts.py smollm2_360m
   .venv\Scripts\python.exe other_studies\complete_study\language_models\import_language_model_forecasts.py qwen2_5_0_5b
   .venv\Scripts\python.exe other_studies\complete_study\language_models\import_language_model_forecasts.py llama_3_2_1b
   .venv\Scripts\python.exe other_studies\complete_study\language_models\kuma\import_from_kuma.py
   .venv\Scripts\python.exe other_studies\complete_study\step_05_tune_model_families.py
   .venv\Scripts\python.exe other_studies\complete_study\step_05_language_models_secondary_runs.py
   ```

   The imports stop with an error if a split is incomplete or holds a forecast that is not a probability: delete that split's CSV in `main_runs/<model>/<run>/` on Kuma and submit the model again. Step 5 then includes the language models in its summary, and the last script analyses the secondary runs.

## 5. The test run of step 8

Only when step 8 runs.

1. Locally: `.venv\Scripts\python.exe report_study\large_language_model\prepare_language_model_package.py test`. It writes `data/gpu_exchange/language_model_test_inputs.bin` and its own key, `data/gpu_exchange/test_key.txt`, once: the large language model's test runs use the same package, so it is never written again (the script refuses).
2. Copy `language_model_test_inputs.bin` and `report_study/large_language_model/train_language_model.py` into `~/cs433_kuma`. Write the test key in `~/.cs433_test_key` and `chmod 600 ~/.cs433_test_key`.
3. `bash kuma/submit.sh test` submits 3 jobs; each fits its model once on every development row and forecasts the test rows.
4. Copy `~/cs433_kuma/test_runs/<model>_forecasts.bin` to the local `data/gpu_exchange/test/` and run, for each model, `.venv\Scripts\python.exe other_studies\complete_study\language_models\import_language_model_forecasts.py <model> test`.

Step 8 saves nothing until every language model's test forecasts are imported.
