"""On a GPU job: fit or forecast one outer split, one control, or the test, at one setting, on the device map.

  python run_outer_control_and_test_parts.py --inputs PACKAGE --key-file KEY --output FOLDER
      --context {512,2048} --rate {0.0002,0.0001} --condition {trained,zero_shot,shuffled_texts,second_seed}
      --split {outer_fold_1..outer_fold_5,test} [--dry-run] [--test-authorization step-8]

- trained on an outer split: one fit on the fitting folds, then two forecasts, of the scored fold (part
  `trained`) and of the fitting rows themselves (part `fitting_rows`);
- zero_shot: the forecast of the scored fold with no LoRA and no fit (run with --rate 0.0002, the first rate
  of the grid, recorded in the configuration and not used);
- shuffled_texts: the trained fit with the exercise texts shuffled among exercises in every prompt;
- second_seed: the trained fit with the seed 2028 instead of 2027, forecasting the scored fold only;
- test: the trained fit on every development fold, forecasting the test rows, only with the test package
  (language_model_test_inputs.bin), its own key and --test-authorization step-8, with the condition trained or
  second_seed; the LoRA weights are kept, encrypted, in adapter.bin (adapter_second_seed.bin for the second seed).

The prompt, fit and forecast are those of the repository's
report_study/large_language_model/train_language_model.py. Writes, under FOLDER/development/
context_<context>_lr_<rate> (context_<context>_zero_shot for zero-shot) or FOLDER/test/context_<context>_lr_<rate>:
signatures/<signature>.json, the configuration whose SHA-256 is the signature (package, model, recipe, SHA-256
of each code file); parts/<part>/<split>.bin, as in fit_large_model_parts.py; verified/<condition>_<split>.json,
the SHA-256 of the finished parts, after which a run of the same part only checks them. --dry-run checks the
package and the recipe and prints the signature without loading the model."""

import argparse
from contextlib import contextmanager
import gzip
import hashlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import tarfile
import time

from cryptography.fernet import Fernet
import numpy as np

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "train_language_model.py"
MODEL = "qwen4_35b_a3b_4bit"
DEVELOPMENT_INPUT = "c903f2c378d438048eac15a1e5e898bd6f5d64f29e9e5205c7cbb371b853a82b"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
DEVELOPMENT_KEY_NAME = "key.txt"
OUTER_SPLITS = tuple(f"outer_fold_{fold}" for fold in range(1, 6))
CONDITIONS = ("trained", "zero_shot", "shuffled_texts", "second_seed")
SECOND_SEED = 2028


def split_indices(rows, splits, name):
    """The fitting and the scored row indices of the split, after checking its folds and the rows."""
    selected = [split for split in splits if split["name"] == name]
    if len(selected) != 1:
        raise ValueError("The input must contain exactly one matching split.")
    split, = selected
    fitting_folds = set(split["fitting_folds"])
    scored_fold = split["scored_fold"]
    folds = {row["fold"] for row in rows}
    expected_folds = {1, 2, 3, 4, 5}
    if name == "test":
        if fitting_folds != expected_folds or scored_fold != 0:
            raise ValueError("The test must fit all five development folds and score fold zero.")
        expected_folds.add(0)
    elif scored_fold != int(name[-1]) or fitting_folds != expected_folds - {scored_fold}:
        raise ValueError("The requested outer split does not have its expected fit and scored folds.")
    if folds != expected_folds:
        raise ValueError("The exchange package does not have its expected folds.")
    seen = set()
    learner_folds = {}
    for row in rows:
        activity_id = str(row["activity_id"])
        if activity_id in seen or learner_folds.setdefault(row["learner_id"], row["fold"]) != row["fold"]:
            raise ValueError("The package has duplicate activity IDs or a learner spanning folds.")
        seen.add(activity_id)
    labels = np.array([row["fold"] for row in rows])
    return np.flatnonzero(np.isin(labels, list(fitting_folds))), np.flatnonzero(labels == scored_fold)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configuration(inputs, recipe):
    """The configuration a part's signature hashes: package, model, recipe and the SHA-256 of each code file."""
    sources = {"core": CORE, "trainer": HERE / "fit_large_model_parts.py",
               "device_alignment": HERE / "device_alignment.py", "device_map": HERE / "device_map.json",
               "report_runner": HERE / "run_outer_control_and_test_parts.py",
               "placement": HERE / "device_placement.py",
               "bootstrap": HERE / "run_parts_in_sequence.py", "dependencies": HERE / "requirements_gpu.txt",
               "cache_setup": HERE / "download_model_and_kernels.py",
               "placement_plan": HERE / "pinned_run_settings.json"}
    return {"input": digest(inputs), "model": MODEL, "revision": REVISION,
            "recipe": recipe, "lora_rank": 16, "lora_alpha": 16,
            **{key: digest(path) for key, path in sources.items()}}


def setting_dir(root, condition, context, rate, split):
    if split == "test":
        return root / "test" / f"context_{context}_lr_{rate}"
    suffix = "zero_shot" if condition == "zero_shot" else f"lr_{rate}"
    return root / "development" / f"context_{context}_{suffix}"


@contextmanager
def verified_placement(trainer, torch, manifest):
    """While open, the model loads on the device map, keeps the n-gram table in host memory, and is checked to
    have every decoder layer on its GPU."""
    from transformers import modeling_utils
    from device_placement import LAYER_RANGES, NGRAM_TABLE_SUFFIX, preserve_native_cpu_table

    if torch.cuda.device_count() != 4 or any(
        "A100" not in torch.cuda.get_device_name(gpu)
        or not 39 <= torch.cuda.get_device_properties(gpu).total_memory / (1 << 30) <= 41
        for gpu in range(4)
    ):
        raise RuntimeError("The pinned map requires four A100 40 GB GPUs.")
    if torch.__version__.split("+")[0] != "2.14.0" or torch.version.cuda != "12.6":
        raise RuntimeError("The runtime must use PyTorch 2.14.0 and CUDA 12.6.")
    original_map = modeling_utils._get_device_map
    original_load = trainer.load_large_model
    native_table = None

    def resolve_map(model, device_map, max_memory, hf_quantizer):
        nonlocal native_table
        if device_map == manifest["device_map"]:
            device_map, native_table = preserve_native_cpu_table(model, device_map)
        return original_map(model, device_map, max_memory, hf_quantizer)

    def load(*args):
        model, loader = original_load(*args)
        if native_table is None or model.get_parameter(native_table).device.type != "cpu":
            raise RuntimeError("The architecture-managed n-gram table must stay in host RAM.")
        prefix = native_table.removesuffix(NGRAM_TABLE_SUFFIX).rsplit(".", 1)[0]
        for gpu, (start, stop) in enumerate(LAYER_RANGES):
            for index in range(start, stop):
                layer = model.get_submodule(f"{prefix}.{index}")
                if layer.attn_hyper_connection.hc_norm.weight.device != torch.device("cuda", gpu):
                    raise RuntimeError(f"Decoder layer {index} differs from the validated map.")
        print(f"PLACEMENT_OK {loader}", flush=True)
        return model, loader

    modeling_utils._get_device_map = resolve_map
    trainer.load_large_model = load
    try:
        yield
    finally:
        trainer.load_large_model = original_load
        modeling_utils._get_device_map = original_map


def fit_and_predict(trainer, rows, fitting, predictions, recipe, condition, cipher, test):
    """Load the model, fit unless zero-shot, and forecast each set of rows of `predictions`; for the test, also
    return the LoRA weights as an encrypted tar.gz."""
    import peft
    import torch
    import transformers
    core = trainer.load_core(CORE)
    from device_alignment import install_qwen4_ngram_alignment
    from device_placement import MODEL as hub_model

    manifest_path = HERE / "device_map.json"
    os.environ["DEVICE_MAP_FILE"] = str(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    started = time.monotonic()
    tokenizer = trainer.load_tokenizer(transformers, hub_model, REVISION)
    tokens = trainer.answer_tokens(tokenizer, recipe["answer_words"])
    answer_ids = [word[0] for word in tokens]
    if answer_ids != [4252, 4808]:
        raise RuntimeError("The tokenizer disagrees with the validated answer tokens.")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("The tokenizer has no padding or EOS token.")
    prompt_rows = core.shuffled_texts(rows, recipe["seed"]) if condition == "shuffled_texts" else rows
    prompts = core.encode_prompts(prompt_rows, tokenizer, recipe["context_tokens"])
    torch.manual_seed(recipe["seed"])
    with verified_placement(trainer, torch, manifest):
        for gpu in range(4):
            torch.cuda.reset_peak_memory_stats(gpu)
        model, loader = trainer.load_large_model(torch, transformers, hub_model, REVISION, "4bit")
    install_qwen4_ngram_alignment(model)
    placement = set(map(str, getattr(model, "hf_device_map", {}).values()))
    if not placement or placement & {"cpu", "disk"}:
        raise RuntimeError("The pinned map requires unexpected CPU or disk offload.")
    parameter_bytes, native_cpu_bytes = trainer.placement_sizes(model)
    input_device = model.get_input_embeddings().weight.device
    head = model.get_output_embeddings()
    if input_device.type != "cuda" or head is None or head.weight.device.type != "cuda":
        raise RuntimeError("Both the input embeddings and float32 output head must be on GPUs.")
    if not callable(getattr(model, "get_decoder", None)):
        raise RuntimeError("The loaded text model does not support the validated output head.")
    projections = []
    if condition != "zero_shot":
        projections = trainer.lora_targets(model, torch)
        if len(projections) != 320:
            raise RuntimeError("The loaded model must expose the validated 320 LoRA targets.")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model = peft.get_peft_model(model, peft.LoraConfig(
            r=16, lora_alpha=16, lora_dropout=0.0, target_modules=projections, task_type="CAUSAL_LM",
        ))
        if not any(parameter.requires_grad for parameter in model.parameters()):
            raise RuntimeError("LoRA did not create trainable weights.")
    with torch.cuda.device(input_device):
        if condition != "zero_shot":
            targets = np.array([answer_ids[0] if row["correct"] else answer_ids[1] for row in rows])
            core.fit(model, prompts, targets, fitting, recipe, pad_id)
        forecasts = {name: core.forecast(model, prompts, indices, answer_ids, pad_id)
                     for name, indices in predictions.items()}
    adapter = None
    if test:
        with TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            archive = io.BytesIO()
            with tarfile.open(fileobj=archive, mode="w:gz") as output:
                for file in sorted(Path(directory).iterdir()):
                    output.add(file, arcname=file.name)
            adapter = cipher.encrypt(archive.getvalue())
    for gpu in range(4):
        torch.cuda.synchronize(gpu)
    diagnostics = {
        "seconds": round(time.monotonic() - started, 2), "model_class": loader,
        "gpus": [torch.cuda.get_device_name(gpu) for gpu in range(4)],
        "peak_gpu_memory_gb_per_device": [round(torch.cuda.max_memory_allocated(gpu) / 1e9, 3)
                                          for gpu in range(4)],
        "model_parameter_bytes_by_device": parameter_bytes,
        "architecture_managed_cpu_parameter_bytes": native_cpu_bytes,
        "lora_targets": projections,
        "versions": {name: version(name) for name in ("torch", "transformers", "peft", "bitsandbytes")},
    }
    return forecasts, diagnostics, tokens, adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, choices=(512, 2048), required=True)
    parser.add_argument("--rate", choices=("0.0001", "0.0002"), required=True)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--split", choices=(*OUTER_SPLITS, "test"), required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--test-authorization", choices=("step-8",))
    args = parser.parse_args()
    os.umask(0o077)
    test = args.split == "test"
    if test and (args.test_authorization != "step-8" or args.condition not in ("trained", "second_seed")
                 or args.inputs.name != "language_model_test_inputs.bin"
                 or args.key_file.name == DEVELOPMENT_KEY_NAME):
        parser.error("Test fit requires step-8 authorization, test input and a separate key.")
    if not test and digest(args.inputs) != DEVELOPMENT_INPUT:
        parser.error("The development input does not match the package of the runs.")
    if args.condition == "zero_shot" and args.rate != "0.0002":
        parser.error("Zero-shot uses the first grid rate in its metadata and does not fit.")
    if args.key_file.stat().st_mode & 0o777 != 0o600:
        parser.error("The exchange key must have mode 600.")
    cipher = Fernet(args.key_file.read_bytes().strip())
    package = json.loads(gzip.decompress(cipher.decrypt(args.inputs.read_bytes())))
    rows = package["rows"]
    fitting, scored = split_indices(rows, package["splits"], args.split)
    recipe = {**package["recipe"], "context_tokens": args.context, "learning_rate": float(args.rate),
              "micro_batch": 8 if args.context == 512 else 4}
    if any(recipe.get(key) != value for key, value in {"weight_decay": 0.01, "epochs": 1,
           "effective_batch": 16, "seed": 2027, "answer_words": [" correct", " wrong"]}.items()):
        raise ValueError("The package no longer matches the report recipe.")
    if args.condition == "second_seed":
        recipe["seed"] = SECOND_SEED
    config = configuration(args.inputs, recipe)
    config_bytes = json.dumps(config, sort_keys=True).encode()
    signature = hashlib.sha256(config_bytes).hexdigest()
    predictions = {args.condition: scored}
    if args.condition == "trained" and not test:
        predictions["fitting_rows"] = fitting
    print(f"PREFLIGHT {args.condition}/{args.split} {signature} fit_rows={len(fitting)} "
          f"scored_rows={len(scored)}", flush=True)
    if args.dry_run:
        return

    import fit_large_model_parts as trainer

    output = setting_dir(args.output, args.condition, args.context, args.rate, args.split)
    config_path = output.parent / "signatures" / f"{signature}.json"
    trainer.atomic_write(config_path, config_bytes + b"\n")
    paths = {name: output / "parts" / name / f"{args.split}.bin" for name in predictions}
    ids = {name: [str(rows[i]["activity_id"]) for i in indices] for name, indices in predictions.items()}
    marker = output / "verified" / f"{args.condition}_{args.split}.json"
    adapter_path = output / ("adapter.bin" if args.condition == "trained" else f"adapter_{args.condition}.bin")
    with trainer.part_lock(marker):
        if marker.is_file():
            hashes = json.loads(marker.read_text())
            for name, path in paths.items():
                trainer.read_part(cipher, path, signature, (name, args.split), ids[name])
                if digest(path) != hashes[name]:
                    raise ValueError("The saved part does not match the completed fit manifest.")
            if test and digest(adapter_path) != hashes["adapter"]:
                raise ValueError("The saved adapter does not match the completed fit manifest.")
            print(f"CHECKPOINT VERIFIED {args.condition}/{args.split} {signature}", flush=True)
            return
        forecasts, diagnostics, tokens, adapter = fit_and_predict(
            trainer, rows, fitting, predictions, recipe, args.condition, cipher, test,
        )
        hashes = {}
        for name, path in paths.items():
            record = {"signature": signature, "part": [name, args.split],
                      "forecast": trainer.forecast_csv(ids[name], forecasts[name]),
                      "diagnostics": diagnostics, "answer_tokens": tokens}
            trainer.atomic_write(path, trainer.encode_part(cipher, record))
            trainer.read_part(cipher, path, signature, (name, args.split), ids[name])
            hashes[name] = digest(path)
        if test:
            trainer.atomic_write(adapter_path, adapter)
            hashes["adapter"] = digest(adapter_path)
        trainer.atomic_write(marker, json.dumps(hashes, sort_keys=True).encode())
        print(f"CHECKPOINT COMPLETE {args.condition}/{args.split} {signature} "
              f"{diagnostics['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
