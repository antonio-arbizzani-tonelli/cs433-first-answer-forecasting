"""On a fresh GPU job: build the Python environment and the model cache in a temporary folder, then run one stage.

  python set_up_job.py inner --root ROOT --key-file KEY --context 512 --rate 0.0002
  python set_up_job.py outer --root ROOT --key-file KEY --context 512 --rate 0.0002 --condition trained
      --splits outer_fold_1,outer_fold_2,outer_fold_3,outer_fold_4,outer_fold_5
  python set_up_job.py test --root ROOT --key-file TEST_KEY --context 512 --rate 0.0002 [--condition second_seed]

ROOT holds the package (language_model_inputs.bin, or language_model_test_inputs.bin for the test); KEY is its
key file, readable by its owner only. The job needs 4 A100 40 GB GPUs and 125 GiB of free disk for the weights.
In a temporary folder, the script creates a virtual environment on a Python with PyTorch 2.14.0 for CUDA 12.6
(installing it if needed), installs requirements_gpu.txt, downloads the model and kernels with
download_model_and_kernels.py, then runs, offline: train_on_inner_splits.py (inner), run_parts_in_sequence.py
(outer), or run_outer_control_and_test_parts.py on the split `test` (test; condition trained, or second_seed). The outer and test stages first check
the package and print the signature (--dry-run) before the download."""

import argparse
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inner", "outer", "test"))
    parser.add_argument("--root", type=pathlib.Path, required=True)
    parser.add_argument("--key-file", type=pathlib.Path, required=True)
    parser.add_argument("--context", required=True)
    parser.add_argument("--rate", required=True)
    parser.add_argument("--condition")
    parser.add_argument("--splits")
    args = parser.parse_args()

    work = pathlib.Path(tempfile.mkdtemp(prefix="qwen4-job-"))
    os.chdir(work)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"], check=True)
    print(f"WORKDIR {work} free {shutil.disk_usage(work).free / (1 << 30):.1f} GiB", flush=True)
    if shutil.disk_usage(work).free < 125 * (1 << 30):
        sys.exit("SETUP: less than 125 GiB free for pinned public weights")
    os.environ.update(HF_HOME=str(work / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      HF_XET_CHUNK_CACHE_SIZE_BYTES="0", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                      TOKENIZERS_PARALLELISM="false")
    root = args.root
    key_path = args.key_file
    input_name = "language_model_test_inputs.bin" if args.stage == "test" else "language_model_inputs.bin"
    if not (root / input_name).is_file():
        sys.exit("STAGING: pinned encrypted input is missing")
    if not key_path.is_file():
        sys.exit("STAGING: the key file is missing")
    os.environ["HOME"] = str(work)
    # The setup below must finish within 85 minutes.
    deadline = time.monotonic() + 85 * 60

    def call(command, **options):
        return subprocess.run(command, timeout=max(1, deadline - time.monotonic()), **options)

    torch_check = "import torch; assert torch.__version__.split('+')[0]=='2.14.0' and torch.version.cuda=='12.6'"
    python_candidates = ("/opt/conda/bin/python", "/opt/venv/bin/python", sys.executable)
    base = sys.executable
    for candidate in python_candidates:
        if pathlib.Path(candidate).is_file() and call([candidate, "-c", torch_check], capture_output=True).returncode == 0:
            base = candidate
            break
    print(f"SETUP: creating an isolated environment from {base}", flush=True)
    venv = work / "venv"
    created = call([base, "-m", "venv", "--system-site-packages", str(venv)], capture_output=True)
    if created.returncode != 0:
        tools = work / "venv-tools"
        call([base, "-m", "pip", "install", "--disable-pip-version-check",
              "--no-cache-dir", "--target", str(tools), "virtualenv"], check=True)
        call([base, "-m", "virtualenv", "--system-site-packages", str(venv)],
             env={**os.environ, "PYTHONPATH": str(tools)}, check=True)
    python = str(venv / "bin/python")

    def run(*arguments):
        return call([python, "-u", *arguments], check=True)

    if call([python, "-c", torch_check], capture_output=True).returncode != 0:
        print("SETUP: installing PyTorch 2.14.0 CUDA 12.6 in the isolated environment", flush=True)
        run("-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir",
            "--index-url", "https://download.pytorch.org/whl/cu126", "torch==2.14.0")
    run("-c", torch_check)
    print("SETUP: installing pinned public packages in the isolated environment", flush=True)
    run("-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir", "-r", str(HERE / "requirements_gpu.txt"))
    run("-c", torch_check)

    if args.stage == "inner":
        stage = [str(HERE / "train_on_inner_splits.py"), "--root", str(root), "--key-file", str(key_path),
                 "--context", args.context, "--rate", args.rate]
    elif args.stage == "outer":
        stage = [str(HERE / "run_parts_in_sequence.py"), "--root", str(root), "--key-file", str(key_path),
                 "--context", args.context, "--rate", args.rate, "--condition", args.condition,
                 "--splits", args.splits]
    else:
        stage = [str(HERE / "run_outer_control_and_test_parts.py"), "--inputs", str(root / input_name),
                 "--key-file", str(key_path), "--output", str(root / "outer_and_test"),
                 "--context", args.context, "--rate", args.rate, "--condition", args.condition or "trained", "--split", "test",
                 "--test-authorization", "step-8"]
    if args.stage != "inner":
        run(*stage, "--dry-run")
    print("SETUP: downloading public weights and kernels", flush=True)
    run(str(HERE / "download_model_and_kernels.py"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    subprocess.run([python, "-u", *stage], check=True)


if __name__ == "__main__":
    main()
