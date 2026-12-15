"""On Kuma: one task of the language models' secondary runs: one secondary run (a context size or a
seed, from secondary_runs.json), one model, one outer split (protocol section 7, secondary).

Usage (from kuma_job_array.sbatch, with the key in the environment variable EXCHANGE_KEY):
    python run_secondary_task.py PACKAGE OUTPUT_FOLDER RUN MODEL SPLIT

The model is fitted and forecasts with the functions of train_language_model.py, unchanged; only the context
size and the seed of the recipe change. Before each fit the generator is seeded, so that the LoRA
matrices start the same way for a given seed. If a fit runs out of GPU memory, it starts again with
micro-batches half as large: the effective batch, so the fit, stays the same.

Writes OUTPUT_FOLDER/RUN/MODEL/<kind>/SPLIT.csv for every kind of the run (a "trained" fit also writes
trained_fitting_rows/SPLIT.csv, its forecasts of its own fitting rows) and OUTPUT_FOLDER/RUN/MODEL/
logs/SPLIT.json (seconds, peak GPU memory, micro-batch, GPU, library versions, model revision, job).
A finished kind is skipped."""

import gc
import json
import os
from pathlib import Path
import platform
import socket
import sys
import time

import numpy as np
import peft
import torch
import transformers

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import train_language_model as base  # noqa: E402


def write_atomically(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text(text)
    os.replace(temporary, path)


def forecast_table(rows, positions, probabilities):
    return "\n".join(["activity_id,forecast"] + [f"{rows[i]['activity_id']},{p:.6f}"
                                                 for i, p in zip(positions, probabilities)]) + "\n"


def fitted_model(settings, prompts, targets, fitting, recipe, pad_id, revisions):
    """The model fitted with the recipe; on running out of memory, again with half the micro-batch."""
    micro_batch = recipe["micro_batch"]
    while True:
        torch.manual_seed(recipe["seed"])
        model = base.prepare_training(base.load_model(settings, revisions), settings)
        try:
            base.fit(model, prompts, targets, fitting, {**recipe, "micro_batch": micro_batch}, pad_id)
            return model, micro_batch
        except torch.OutOfMemoryError:
            if micro_batch == 1:
                raise
        # outside the except block, so that the failed fit's tensors are no longer referenced
        del model
        gc.collect()
        torch.cuda.empty_cache()
        micro_batch //= 2
        print(f"out of memory: micro-batch {micro_batch}", flush=True)


def main(package_path, output_folder, run, model_name, split_name):
    plan = json.loads((HERE / "secondary_runs.json").read_text())[run]
    folder = Path(output_folder) / run / model_name
    if all((folder / kind / f"{split_name}.csv").exists() for kind in plan["kinds"]):
        print("already done:", run, model_name, split_name)
        return
    package = base.read_package(package_path, os.environ["EXCHANGE_KEY"].encode())
    settings, rows = package["models"][model_name], package["rows"]
    recipe = {**package["recipe"], "context_tokens": plan["context_tokens"], "seed": plan["seed"]}
    split = next(split for split in package["splits"] if split["name"] == split_name)
    tokenizer = transformers.AutoTokenizer.from_pretrained(settings["model"], revision=settings["revision"])
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    answer_ids = [tokenizer(word, add_special_tokens=False).input_ids[0] for word in recipe["answer_words"]]
    targets = np.array([answer_ids[0] if row["correct"] else answer_ids[1] for row in rows])
    folds = np.array([row["fold"] for row in rows])
    fitting = np.flatnonzero(np.isin(folds, split["fitting_folds"]))
    scored = np.flatnonzero(folds == split["scored_fold"])
    log_path = folder / "logs" / f"{split_name}.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {
        "run": run, "model": settings["model"], "split": split_name, "recipe": recipe, "revisions": {}, "kinds": {},
        "answer_token_ids": answer_ids}
    for kind in plan["kinds"]:
        if (folder / kind / f"{split_name}.csv").exists():
            continue
        started = time.time()
        torch.cuda.reset_peak_memory_stats()
        kind_rows = base.shuffled_texts(rows, recipe["seed"]) if kind == "shuffled_texts" else rows
        prompts = base.encode_prompts(kind_rows, tokenizer, recipe["context_tokens"])
        micro_batch = None
        if kind == "zero_shot":
            model = base.load_model(settings, log["revisions"])
        else:
            model, micro_batch = fitted_model(settings, prompts, targets, fitting, recipe, pad_id, log["revisions"])
        if kind == "trained":
            write_atomically(folder / "trained_fitting_rows" / f"{split_name}.csv", forecast_table(
                rows, fitting, base.forecast(model, prompts, fitting, answer_ids, pad_id)))
        write_atomically(folder / kind / f"{split_name}.csv", forecast_table(
            rows, scored, base.forecast(model, prompts, scored, answer_ids, pad_id)))
        log["kinds"][kind] = {"seconds": round(time.time() - started), "micro_batch": micro_batch,
                              "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        log.update({"gpu": torch.cuda.get_device_name(), "host": socket.gethostname(),
                    "slurm_job": os.environ.get("SLURM_JOB_ID"), "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
                    "versions": {"python": platform.python_version(), "torch": torch.__version__,
                                 "transformers": transformers.__version__, "peft": peft.__version__}})
        write_atomically(log_path, json.dumps(log, indent=1))
        print(run, model_name, split_name, kind, log["kinds"][kind], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(*sys.argv[1:6])
