"""On a GPU job: fit one setting (prompt length, learning rate) on the 20 inner splits, one process per split.

  python train_on_inner_splits.py --root ROOT --key-file ROOT/key.txt --context 512 --rate 0.0002

ROOT holds the package, language_model_inputs.bin; the key file must be named key.txt and readable by its owner
only (mode 600). The script checks the SHA-256 of the core (the repository's train_language_model.py) and of the
package against pinned_run_settings.json, writes device_map.json from the model's cached config, then runs
fit_large_model_parts.py on each inner split in a fresh process, outer fold 5 first, with the key in the
environment variable EXCHANGE_KEY and the device map checked at loading. Parts go to
ROOT/inner_splits/lr_<rate>/qwen4_35b_a3b_4bit/context_<context>/parts/trained/<split>.bin, the log to
ROOT/logs/context_<context>_lr_<rate>.out; a finished split is checked and skipped when the job runs again."""

from argparse import ArgumentParser
from functools import wraps
from pathlib import Path
import hashlib
import json
import os
import stat
import subprocess
import sys

from device_placement import LAYER_RANGES, MODEL, NGRAM_TABLE_SUFFIX, REVISION, create_manifest, preserve_native_cpu_table


HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "train_language_model.py"
RESULT_ROOT = "inner_splits"
RATES = ("0.0002", "0.0001")
INPUT_NAME = "language_model_inputs.bin"
KEY_NAME = "key.txt"
SPLITS = tuple(
    f"outer_fold_{outer}_inner_fold_{inner}"
    for outer in range(5, 0, -1) for inner in range(1, 6) if inner != outer
)


def split_arguments(root, context, rate, micro_batch, split):
    return [
        "qwen4_35b_a3b_4bit", "--context-tokens", str(context), "--learning-rate", rate,
        "--micro-batch", str(micro_batch), "--condition", "trained", "--split", split,
        "--core", str(CORE), "--inputs", str(root / INPUT_NAME),
        "--revisions", str(HERE / "model_revisions.json"),
        "--output", str(root / RESULT_ROOT / f"lr_{rate}"),
    ]


def run_split(manifest, arguments):
    """Run fit_large_model_parts.main on one split, loading the model on the device map and checking that
    every decoder layer is on its GPU and the n-gram table in host memory."""
    import torch
    from transformers import modeling_utils
    import fit_large_model_parts as trainer

    if torch.cuda.device_count() != 4 or any(
        "A100" not in torch.cuda.get_device_name(gpu)
        or not 39 <= torch.cuda.get_device_properties(gpu).total_memory / (1 << 30) <= 41
        for gpu in range(4)
    ):
        raise RuntimeError("The device map requires four A100 40 GB devices.")
    if torch.__version__.split("+")[0] != "2.14.0" or torch.version.cuda != "12.6":
        raise RuntimeError("The pinned PyTorch and CUDA versions are required.")
    resolve_device_map = modeling_utils._get_device_map
    load_large_model = trainer.load_large_model
    native_table = None

    def resolve_map(model, device_map, max_memory, hf_quantizer):
        nonlocal native_table
        if device_map == manifest["device_map"]:
            device_map, native_table = preserve_native_cpu_table(model, device_map)
        return resolve_device_map(model, device_map, max_memory, hf_quantizer)

    @wraps(load_large_model)
    def load_and_check(*args, **kwargs):
        model, loader = load_large_model(*args, **kwargs)
        if native_table is None or model.get_parameter(native_table).device.type != "cpu":
            raise RuntimeError("The model's native n-gram table must remain on CPU.")
        prefix = native_table.removesuffix(NGRAM_TABLE_SUFFIX).rsplit(".", 1)[0]
        for gpu, (start, stop) in enumerate(LAYER_RANGES):
            for index in range(start, stop):
                layer = model.get_submodule(f"{prefix}.{index}")
                actual = layer.attn_hyper_connection.hc_norm.weight.device
                if actual != torch.device("cuda", gpu):
                    raise RuntimeError(f"Decoder layer {index} is on {actual}, expected cuda:{gpu}.")
        print(f"PLACEMENT_OK {loader}", flush=True)
        return model, loader

    sys.argv = [str(HERE / "fit_large_model_parts.py"), *arguments]
    modeling_utils._get_device_map = resolve_map
    trainer.load_large_model = load_and_check
    try:
        trainer.main(trainer.parse_args())
    finally:
        trainer.load_large_model = load_large_model
        modeling_utils._get_device_map = resolve_device_map


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--context", type=int, choices=(512, 2048), required=True)
    parser.add_argument("--rate", choices=RATES, required=True)
    parser.add_argument("--split", choices=SPLITS)
    args = parser.parse_args()
    os.umask(0o077)

    plan = json.loads((HERE / "pinned_run_settings.json").read_text(encoding="utf-8"))
    if (plan["model"], plan["revision"], plan["loading"]) != (MODEL, REVISION, "4bit"):
        raise RuntimeError("The pinned run settings do not match the Qwen4 recipe.")
    micro_batch = plan["contexts"][str(args.context)]["micro_batch"]
    map_path = HERE / "device_map.json"
    # The child process of one split.
    if args.split:
        os.environ["DEVICE_MAP_FILE"] = str(map_path)
        run_split(json.loads(map_path.read_text(encoding="utf-8")),
                  split_arguments(args.root, args.context, args.rate, micro_batch, args.split))
        return

    if args.key_file.name != KEY_NAME or stat.S_IMODE(args.key_file.stat().st_mode) != 0o600:
        raise RuntimeError(f"The private exchange key must be in {KEY_NAME} with mode 600.")
    for path in (CORE, args.root / INPUT_NAME):
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != plan["sha256"][path.name]:
            raise RuntimeError(f"SHA-256 mismatch for {path.name}.")

    from huggingface_hub import hf_hub_download

    def cached_json(name):
        path = Path(hf_hub_download(MODEL, name, revision=REVISION, local_files_only=True))
        return json.loads(path.read_text(encoding="utf-8"))

    index = cached_json("model.safetensors.index.json")
    manifest = create_manifest(index["weight_map"], cached_json("config.json"))
    map_path.write_text(json.dumps(manifest), encoding="utf-8")
    log_directory = args.root / "logs"
    log_directory.mkdir(exist_ok=True)
    job_label = f"context_{args.context}_lr_{args.rate}"
    environment = {**os.environ, "EXCHANGE_KEY": args.key_file.read_text(encoding="utf-8").strip()}
    with (log_directory / f"{job_label}.out").open("a", encoding="utf-8", buffering=1) as log:
        for split in SPLITS:
            print(f"SPLIT {job_label} {split}", flush=True)
            print(f"SPLIT {job_label} {split}", file=log)
            with subprocess.Popen(
                [sys.executable, "-u", __file__, *sys.argv[1:], "--split", split],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                env=environment,
            ) as child:
                for line in child.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                if child.wait():
                    raise SystemExit(child.returncode)
        print(f"SETTING_COMPLETE {job_label} {len(SPLITS)}", flush=True)
        print(f"SETTING_COMPLETE {job_label} {len(SPLITS)}", file=log)


if __name__ == "__main__":
    main()
