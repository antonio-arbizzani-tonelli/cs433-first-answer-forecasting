"""On a GPU job: download, or check offline, the model and the GPU kernels at the revisions of
pinned_run_settings.json, into the Hugging Face cache.

  python download_model_and_kernels.py [--plan pinned_run_settings.json] [--offline]

Run by set_up_job.py before any fit; stops if a weight shard or a kernel build is missing."""

from argparse import ArgumentParser
import json
from pathlib import Path
import tempfile

from huggingface_hub import snapshot_download


def prepare(plan_path, offline):
    plan = json.loads(plan_path.read_text())
    files = (
        "config.json", "configuration.json", "generation_config.json", "model.safetensors.index.json",
        "model-*.safetensors", "preprocessor_config.json", "processor_config.json",
        "video_preprocessor_config.json", "tokenizer_config.json", "tiktoken.model",
        "encoding_qwen4.py", "tokenization_qwen4.py",
    )
    model = Path(snapshot_download(
        plan["model"], revision=plan["revision"], local_files_only=offline, allow_patterns=files,
    ))
    index = json.loads((model / "model.safetensors.index.json").read_text())
    if any(not (model / shard).is_file() for shard in set(index["weight_map"].values())):
        raise RuntimeError("A model shard is missing.")
    for entry in plan["kernels"]:
        snapshot = Path(snapshot_download(
            entry["repository"], repo_type="kernel", revision=entry["revision"], local_files_only=offline,
            allow_patterns=f"build/{entry['variant']}/*",
        ))
        if not any((snapshot / "build" / entry["variant"]).iterdir()):
            raise RuntimeError(f"The cached variant is empty for {entry['repository']}.")
        # The kernels library finds a kernel by its version tag: point the tag to the pinned revision.
        reference = snapshot.parent.parent / "refs" / entry["version"]
        if reference.is_file() and reference.read_text().strip() == entry["revision"]:
            continue
        if offline:
            raise RuntimeError(f"Missing pinned version in cache for {entry['repository']}.")
        reference.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=reference.parent, mode="w", delete=False) as temporary:
            temporary.write(entry["revision"])
        Path(temporary.name).replace(reference)
    print("Pinned model and kernel cache are ready.", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path(__file__).resolve().with_name("pinned_run_settings.json"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    prepare(args.plan, args.offline)
