# The code that runs on the GPUs

This folder holds the code that fits and forecasts with the large language model ([the large language model](../README.md)). Every run was on EPFL's RCP GPU cluster, in jobs of four A100 40 GB GPUs. The prompt, the fit and the forecast are not here: every script uses [`train_language_model.py`](../train_language_model.py), one folder up, so the repository is copied to the cluster as a whole.

- **What is here:** readable copies that compute the same thing as the code that ran, with clearer names, comments and paths, and with each job receiving its settings as arguments; `set_up_job.py` rewrites the job setup, which in the runs also carried the other files.
- **What ran:** the files exactly as they ran are kept in the data archive under `data/gpu_exchange/large_language_model_runs/code/`, and the run configurations (`signatures/*.json`) record their SHA-256.
- **Inner fits:** in their files as they ran, the training core is named `train_on_colab.py` and reads its key from `COLAB_EXCHANGE_KEY`. **Outer, control and test fits:** they ran [`train_language_model.py`](../train_language_model.py) itself, byte for byte. The names are kept so that the recorded hashes still match.
- **A rerun** with these copies records other code hashes, hence other signatures.
- **The test round**, under `data/gpu_exchange/large_language_model_runs/test_round/`, keeps its code, logs, configurations and encrypted forecasts; its LoRA weights are decrypted on import (see the test in the [large language model's page](../README.md)).

## Files

- [`set_up_job.py`](set_up_job.py) is the entry point of a job. In a temporary folder, it builds a virtual environment on PyTorch 2.14.0 for CUDA 12.6, installs the pinned packages, downloads the model and the kernels, then runs one stage offline: `inner`, `outer` or `test`.
- [`requirements_gpu.txt`](requirements_gpu.txt) pins the Python packages installed on top of PyTorch.
- [`pinned_run_settings.json`](pinned_run_settings.json) pins the model, its revision and its 4-bit loading, the micro-batch of each prompt length, the SHA-256 of the core and of the development package, and the revision of each GPU kernel.
- [`download_model_and_kernels.py`](download_model_and_kernels.py) downloads, or checks offline, the model's files and the kernels at the revisions of `pinned_run_settings.json`.
- [`model_revisions.json`](model_revisions.json) gives the model's revision to `fit_large_model_parts.py`.
- [`device_placement.py`](device_placement.py) builds the device map: decoder layers 0-9, 10-19, 20-30 and 31-39 on GPUs 0 to 3, the output head on GPU 3, the rest on GPU 0. At loading, it keeps in host memory the n-gram table that the architecture places there itself.
- [`device_map.json`](device_map.json) is that map, as built from the model's configuration at its revision.
- [`device_alignment.py`](device_alignment.py) moves the inputs of each layer to the GPU that holds it, and the outputs back.
- [`fit_large_model_parts.py`](fit_large_model_parts.py) loads the model in 4 bits on the device map, adds LoRA (rank 16, alpha 16, no dropout, on every linear layer of the attention blocks), fits and forecasts one part, and writes it encrypted; it also holds the helpers the outer runner imports.
- [`train_on_inner_splits.py`](train_on_inner_splits.py) runs one setting on the 20 inner splits, one process per split, with `fit_large_model_parts.py`.
- [`run_outer_control_and_test_parts.py`](run_outer_control_and_test_parts.py) runs one part on an outer split (`trained` with its `fitting_rows`, `zero_shot`, `shuffled_texts`, `second_seed`) or on the test, and writes its configuration to `signatures/<signature>.json`.
- [`run_parts_in_sequence.py`](run_parts_in_sequence.py) runs `run_outer_control_and_test_parts.py` on a list of outer splits, one process each.

## Running each stage

`ROOT` is a folder on the cluster holding the package and its key (`key.txt`, mode 600), both from `data/gpu_exchange/`. Every stage resumes: a finished part is checked and skipped.

Inner fits, once for each of the 4 settings (prompt length 512 or 2048, learning rate 0.0002 or 0.0001):

```bash
python set_up_job.py inner --root ROOT --key-file ROOT/key.txt --context 512 --rate 0.0002
```

Outer fits, with the forecasts of their fitting rows, once for each of the 4 settings:

```bash
python set_up_job.py outer --root ROOT --key-file ROOT/key.txt --context 512 --rate 0.0002 \
    --condition trained --splits outer_fold_1,outer_fold_2,outer_fold_3,outer_fold_4,outer_fold_5
```

Zero-shot, once per fold, at the chosen prompt length (2,048 tokens); the rate must be 0.0002, the grid's first; it is recorded in the configuration and not used:

```bash
python set_up_job.py outer --root ROOT --key-file ROOT/key.txt --context 2048 --rate 0.0002 \
    --condition zero_shot --splits outer_fold_1,outer_fold_2,outer_fold_3,outer_fold_4,outer_fold_5
```

Shuffled texts, once for each outer split, at the setting chosen in its fold (`import_forecasts.py choose`):

```bash
python set_up_job.py outer --root ROOT --key-file ROOT/key.txt --context CONTEXT --rate RATE \
    --condition shuffled_texts --splits outer_fold_K
```

The second seed, once for each outer split, at the setting chosen in its fold:

```bash
python set_up_job.py outer --root ROOT --key-file ROOT/key.txt --context CONTEXT --rate RATE \
    --condition second_seed --splits outer_fold_K
```

Parts of different conditions or splits run in separate jobs at the same time: each writes its own files, and the configurations they share are written atomically with the same content.

Test, only when step 8 runs, at the final setting, with the test package and its own key in `ROOT`:

```bash
python set_up_job.py test --root ROOT --key-file ROOT/test_key.txt --context CONTEXT --rate RATE
python set_up_job.py test --root ROOT --key-file ROOT/test_key.txt --context CONTEXT --rate RATE --condition second_seed
```

The two test fits, with the seeds 2027 and 2028, run as two jobs at the same time.

The inner parts are written under `ROOT/inner_splits/`, the others under `ROOT/outer_and_test/development/` and `ROOT/outer_and_test/test/`; these folders are what [`import_forecasts.py`](../import_forecasts.py) reads back. The inner stage writes the parts only: the configuration its signature hashes (`config` in `fit_large_model_parts.py`) is not written to a file, so its `signatures/<signature>.json` has to be saved from that dictionary before the import.
