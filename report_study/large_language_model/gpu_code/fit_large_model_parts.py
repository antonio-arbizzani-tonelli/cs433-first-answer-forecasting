"""On a GPU: fit and forecast parts of the package with Qwen4-35B-A3B in 4 bits on the 4 GPUs of one job.

  python fit_large_model_parts.py qwen4_35b_a3b_4bit --output FOLDER [--inputs PACKAGE] [--context-tokens N]
      [--learning-rate R] [--micro-batch M] [--split NAME | --tuning-outer-fold K] [--condition C] [--pack-only]

with the package's key in the environment variable EXCHANGE_KEY. train_on_inner_splits.py runs it once per
inner split; run_outer_control_and_test_parts.py imports its helpers (loading the model on the device map, the
LoRA targets, writing and reading parts). The prompt, fit and forecast are those of the repository's
report_study/large_language_model/train_language_model.py (--core).

Each part, one (condition, split), is written once finished to FOLDER/<configuration>/context_<N>/parts/
<condition>/<split>.bin: gzip-compressed JSON (signature, part, forecast CSV, diagnostics, answer tokens)
encrypted with the key. A part already on disk is checked against the signature and its rows, then skipped."""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import platform
import re
import tempfile
import time

from device_alignment import configured_device_map_path, install_qwen4_ngram_alignment, model_device_map


CORE = Path(__file__).resolve().parents[1] / "train_language_model.py"
CONFIGURATIONS = {
    "qwen4_35b_a3b_4bit": ("Qwen/Qwen4-35B-A3B", "4bit"),
}
CONDITIONS = ("trained", "shuffled_texts", "zero_shot")


def build_plan(rows, splits):
    """Every (condition, split) of the package: trained on every split, the two controls on the outer
    splits only, after checking the folds."""
    folds = set()
    learner_folds = {}
    for row in rows:
        fold = row["fold"]
        if learner_folds.setdefault(row["learner_id"], fold) != fold:
            raise ValueError("A learner belongs to multiple folds.")
        folds.add(fold)
    names = set()
    for split in splits:
        name = split["name"]
        if not re.fullmatch(r"[A-Za-z0-9_]+", name) or name in names:
            raise ValueError("Unexpected or duplicate split name.")
        names.add(name)
        fitting = set(split["fitting_folds"])
        scored = split["scored_fold"]
        if not fitting or fitting - folds or scored not in folds or scored in fitting:
            raise ValueError(f"Invalid fitting or scored folds for {name}.")
    if not names:
        raise ValueError("The exchange package contains no splits.")
    return [(condition, split) for condition in CONDITIONS for split in splits
            if condition == "trained" or "inner" not in split["name"]]


def answer_tokens(tokenizer, words):
    ids = [tokenizer(word, add_special_tokens=False).input_ids for word in words]
    if len(ids) != 2 or any(not tokens for tokens in ids) or ids[0][0] == ids[1][0]:
        raise ValueError("The two answers must have different first tokens.")
    return ids


def atomic_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as staged:
        staged.write(payload)
    os.replace(staged.name, path)


@contextmanager
def part_lock(path):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def forecast_csv(activity_ids, probabilities):
    import math

    if len(activity_ids) != len(probabilities) or any(
        not math.isfinite(probability) or not 0 <= probability <= 1 for probability in probabilities
    ):
        raise ValueError("Forecasts must be finite probabilities aligned with the scored rows.")
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("activity_id", "forecast"))
    writer.writerows((activity_id, f"{probability:.6f}")
                     for activity_id, probability in zip(activity_ids, probabilities, strict=True))
    return buffer.getvalue()


def encode_part(cipher, record):
    return cipher.encrypt(gzip.compress(json.dumps(record).encode()))


def read_part(cipher, path, signature, identity, expected_ids):
    """A saved part, after checking its signature, its identity and its rows."""
    record = json.loads(gzip.decompress(cipher.decrypt(path.read_bytes())))
    if record["signature"] != signature or record["part"] != list(identity):
        raise ValueError(f"Checkpoint has different run settings or split identity: {path.name}.")
    reader = csv.DictReader(io.StringIO(record["forecast"]))
    rows = list(reader)
    if reader.fieldnames != ["activity_id", "forecast"] or [row["activity_id"] for row in rows] != expected_ids:
        raise ValueError(f"Checkpoint rows differ from the split: {path.name}.")
    forecast_csv(expected_ids, [float(row["forecast"]) for row in rows])
    return record


def load_core(path):
    spec = importlib.util.spec_from_file_location("train_language_model", path)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    return core


def load_tokenizer(transformers, model_name, revision):
    options = {"revision": revision, "local_files_only": True}
    if model_name == "Qwen/Qwen4-35B-A3B":
        options.update(trust_remote_code=True, code_revision=revision)
    return transformers.AutoTokenizer.from_pretrained(model_name, **options)


def load_large_model(torch, transformers, model_name, revision, loading):
    """The model with NF4 weights and bfloat16 computation, on the device map when one is configured;
    stops if any weight is missing."""
    options = {
        "revision": revision, "local_files_only": True, "dtype": torch.bfloat16, "device_map": "auto",
        "max_memory": {gpu: int(0.85 * torch.cuda.get_device_properties(gpu).total_memory)
                       for gpu in range(torch.cuda.device_count())},
        "output_loading_info": True,
    }
    if loading == "4bit":
        options["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        )
    if model_name == "Qwen/Qwen4-35B-A3B" and (placement := model_device_map(model_name, revision)) is not None:
        options["device_map"] = placement
        del options["max_memory"]
    failures = {}
    for name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        try:
            model, details = getattr(transformers, name).from_pretrained(model_name, **options)
        except (AttributeError, RuntimeError, ValueError, OSError) as exc:
            failures[name] = f"{type(exc).__name__}: {exc}"
            continue
        missing = details.get("missing_keys", ())
        if not missing:
            return model, name
        failures[name] = f"Missing model weights: {len(missing)}"
        del model
        torch.cuda.empty_cache()
    raise RuntimeError(f"The pinned weights did not load: {failures}")


def lora_targets(model, torch):
    """Every linear layer of the attention blocks of the language model (not of the vision encoder)."""
    names = sorted(name for name, module in model.named_modules()
                   if (isinstance(module, torch.nn.Linear) or "Linear" in type(module).__name__)
                   and "attn" in name.lower() and not re.search(r"vision|visual", name, re.IGNORECASE))
    if not names:
        raise ValueError("The loaded language model has no supported attention projections.")
    return names


def placement_sizes(model):
    """Bytes of parameters by device, and the bytes the architecture itself keeps on the CPU."""
    sizes = Counter()
    declared_cpu = 0
    declared_suffixes = tuple(getattr(model, "_no_placement_params", None) or ())
    for name, parameter in model.named_parameters():
        size = parameter.numel() * parameter.element_size()
        sizes[str(parameter.device)] += size
        if parameter.device.type == "cuda":
            continue
        if parameter.device.type == "cpu" and name.endswith(declared_suffixes):
            declared_cpu += size
        else:
            raise RuntimeError("A model parameter is outside CUDA placement without an architecture declaration.")
    return dict(sizes), declared_cpu


def run_part(core, model_name, revision, loading, condition, prompts, answers, fitting, scored, recipe, pad_id):
    """Load the model, add LoRA unless zero-shot, fit on the fitting rows, forecast the scored rows."""
    import peft
    import torch
    import transformers

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This configuration requires an allocated CUDA GPU with BF16 support.")
    devices = list(range(torch.cuda.device_count()))
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    torch.manual_seed(recipe["seed"])
    model, model_class = load_large_model(torch, transformers, model_name, revision, loading)
    if model_name == "Qwen/Qwen4-35B-A3B":
        install_qwen4_ngram_alignment(model)
    placement = set(map(str, getattr(model, "hf_device_map", {}).values()))
    if not placement or placement & {"cpu", "disk"}:
        raise RuntimeError("The pinned model requires CPU/disk offload with this GPU allocation.")
    parameter_bytes, native_cpu_bytes = placement_sizes(model)
    input_device = model.get_input_embeddings().weight.device
    head = model.get_output_embeddings()
    if input_device.type != "cuda" or head is None or head.weight.device.type != "cuda":
        raise RuntimeError("The input embeddings and output head must be on CUDA.")
    if not callable(getattr(model, "get_decoder", None)):
        raise RuntimeError("The loaded model does not expose the text decoder required by the FP32 head.")
    load_memory = [round(torch.cuda.memory_allocated(gpu) / 1e9, 3) for gpu in devices]
    projections = []
    if condition != "zero_shot":
        projections = lora_targets(model, torch)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model = peft.get_peft_model(model, peft.LoraConfig(
            r=16, lora_alpha=16, lora_dropout=0.0, target_modules=projections, task_type="CAUSAL_LM",
        ))
        if not any(parameter.requires_grad for parameter in model.parameters()):
            raise RuntimeError("LoRA did not create any trainable parameters.")
    answer_ids, targets = answers
    with torch.cuda.device(input_device):
        if condition != "zero_shot":
            core.fit(model, prompts, targets, fitting, recipe, pad_id)
        probabilities = core.forecast(model, prompts, scored, answer_ids, pad_id)
    for device in devices:
        torch.cuda.synchronize(device)
    diagnostics = {
        "seconds": round(time.monotonic() - started, 2), "model_class": model_class,
        "gpus": [torch.cuda.get_device_name(gpu) for gpu in devices], "offloaded_to_cpu": False,
        "model_parameter_bytes_by_device": parameter_bytes,
        "architecture_managed_cpu_parameter_bytes": native_cpu_bytes,
        "gpu_memory_after_loading_gb_per_device": load_memory,
        "peak_gpu_memory_gb_per_device": [round(torch.cuda.max_memory_allocated(gpu) / 1e9, 3)
                                         for gpu in devices],
        "lora_targets": projections,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "peft": peft.__version__},
    }
    del model
    torch.cuda.empty_cache()
    return probabilities, diagnostics


def pack_complete(cipher, folder, model_key, model_name, revision, context, signature, records):
    """Once every part of the package is in: all forecasts and a log in one encrypted file."""
    forecasts = {condition: {} for condition in CONDITIONS}
    diagnostics = {}
    gpus = set()
    versions = []
    tokens = None
    for condition, split_name, part in records:
        forecasts[condition][split_name] = part["forecast"]
        detail = part["diagnostics"]
        diagnostics[f"{condition}/{split_name}"] = detail
        gpus.update(detail["gpus"])
        if detail["versions"] not in versions:
            versions.append(detail["versions"])
        if tokens is not None and tokens != part["answer_tokens"]:
            raise ValueError("Checkpoints disagree on answer token IDs.")
        tokens = part["answer_tokens"]
    log = {"model": model_name, "revisions": {model_name: revision}, "gpus": sorted(gpus),
           "versions": versions, "context_tokens": context, "answer_token_ids": [word[0] for word in tokens],
           "answer_first_tokens_differ": True, "run_signature": signature, "parts": diagnostics,
           "seconds": {part: values["seconds"] for part, values in diagnostics.items()}}
    artifact = folder / f"{model_key}_forecasts.bin"
    atomic_write(artifact, encode_part(cipher, {"log": log, "forecasts": forecasts}))
    print(f"done: {artifact}", flush=True)


def main(args):
    import numpy as np
    from cryptography.fernet import Fernet

    os.umask(0o077)
    core = load_core(args.core)
    key = os.environ["EXCHANGE_KEY"].encode()
    cipher = Fernet(key)
    package = core.read_package(args.inputs, key)
    rows, recipe = package["rows"], package["recipe"].copy()
    model_name, loading = CONFIGURATIONS[args.configuration]
    revision = json.loads(args.revisions.read_text())[model_name]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("The model manifest must pin a full Hugging Face commit hash.")
    context = args.context_tokens or recipe["context_tokens"]
    recipe["context_tokens"] = context
    if args.learning_rate is not None:
        recipe["learning_rate"] = args.learning_rate
    if args.micro_batch is not None:
        if not 1 <= args.micro_batch <= recipe["micro_batch"]:
            raise ValueError("An explicit micro-batch must be between one and the bundled value.")
        recipe["micro_batch"] = args.micro_batch
    plan = build_plan(rows, package["splits"])
    selected = [(condition, split) for condition, split in plan
                if (args.split is None or args.split == split["name"])
                and (args.condition is None or args.condition == condition)]
    if args.tuning_outer_fold is not None:
        outer_name = f"outer_fold_{args.tuning_outer_fold}"
        outer = next((split for condition, split in plan
                      if condition == "trained" and split["name"] == outer_name), None)
        selected = [(condition, split) for condition, split in selected
                    if condition == "trained" and split["name"].startswith(f"{outer_name}_inner_")]
        if outer is None or len(selected) != 4:
            raise ValueError("A tuning task requires all four inner splits of its outer fold.")
        inner_folds = set(outer["fitting_folds"])
        if ({split["scored_fold"] for _, split in selected} != inner_folds
                or any(set(split["fitting_folds"]) != inner_folds - {split["scored_fold"]}
                       for _, split in selected)):
            raise ValueError("Tuning folds must partition the outer fitting set.")
    if not selected or (args.pack_only and len(selected) != len(plan)):
        raise ValueError("Select an existing split/condition, or pack the entire run.")
    # The signature: SHA-256 of the package, the model, the recipe and the code that runs.
    config = {"input": hashlib.sha256(args.inputs.read_bytes()).hexdigest(), "revision": revision,
              "core": hashlib.sha256(args.core.read_bytes()).hexdigest(), "model": args.configuration,
              "trainer": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "device_alignment": hashlib.sha256(Path(__file__).with_name("device_alignment.py").read_bytes()).hexdigest(),
              "recipe": recipe, "lora_rank": 16, "lora_alpha": 16}
    if model_name == "Qwen/Qwen4-35B-A3B" and (device_map := configured_device_map_path()) is not None:
        config["device_map"] = hashlib.sha256(device_map.read_bytes()).hexdigest()
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    folder = args.output / args.configuration / f"context_{context}"
    folds = np.array([row["fold"] for row in rows])
    tokenizer = None
    prompts = {}
    records = []
    for condition, split in selected:
        name = split["name"]
        scored = np.flatnonzero(folds == split["scored_fold"])
        ids = [str(rows[index]["activity_id"]) for index in scored]
        path = folder / "parts" / condition / f"{name}.bin"
        with part_lock(path):
            if path.exists():
                record = read_part(cipher, path, signature, (condition, name), ids)
                print(f"checkpoint: {condition}/{name} verified", flush=True)
            elif args.pack_only:
                raise ValueError(f"Missing completed split: {condition}/{name}.")
            else:
                if tokenizer is None:
                    import transformers

                    tokenizer = load_tokenizer(transformers, model_name, revision)
                    tokens = answer_tokens(tokenizer, recipe["answer_words"])
                    answer_ids = [word[0] for word in tokens]
                    targets = np.array([answer_ids[0] if row["correct"] else answer_ids[1] for row in rows])
                    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
                    if pad_id is None:
                        raise ValueError("The tokenizer has neither a padding token nor an EOS token.")
                shuffled = condition == "shuffled_texts"
                if shuffled not in prompts:
                    prompt_rows = core.shuffled_texts(rows, recipe["seed"]) if shuffled else rows
                    prompts[shuffled] = core.encode_prompts(prompt_rows, tokenizer, context)
                fitting = np.flatnonzero(np.isin(folds, split["fitting_folds"]))
                probabilities, detail = run_part(
                    core, model_name, revision, loading, condition, prompts[shuffled], (answer_ids, targets),
                    fitting, scored, recipe, pad_id,
                )
                record = {"signature": signature, "part": [condition, name],
                          "forecast": forecast_csv(ids, probabilities),
                          "diagnostics": detail, "answer_tokens": tokens}
                atomic_write(path, encode_part(cipher, record))
                print(f"checkpoint: {condition}/{name} complete ({detail['seconds']} seconds)", flush=True)
        records.append((condition, name, record))
    if len(records) == len(plan):
        pack_complete(cipher, folder, args.configuration, model_name, revision, context, signature, records)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configuration", choices=CONFIGURATIONS)
    parser.add_argument("--core", type=Path, default=CORE)
    parser.add_argument("--inputs", type=Path, default=Path("language_model_inputs.bin"))
    parser.add_argument("--revisions", type=Path, default=Path(__file__).resolve().with_name("model_revisions.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context-tokens", type=int, choices=(512, 2048))
    parser.add_argument("--micro-batch", type=int)
    parser.add_argument("--learning-rate", type=float, choices=(0.0001, 0.0002))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--split")
    selection.add_argument("--tuning-outer-fold", type=int, choices=range(1, 6))
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--pack-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
