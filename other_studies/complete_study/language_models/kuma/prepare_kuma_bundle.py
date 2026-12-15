"""Before the Kuma runs: the bundle of the language models' main and secondary runs.

Usage: python other_studies/complete_study/language_models/kuma/prepare_kuma_bundle.py (after prepare_language_model_package.py)
Writes data/gpu_exchange/kuma_bundle.zip (not in Git). It holds the encrypted package of
prepare_language_model_package.py (development rows only, no test row), train_language_model.py (the
main runs), this folder's
scripts, and three files written here from analysis_settings.py: kuma/secondary_runs.json (the context
size, seed and kinds of each secondary run), kuma/tasks.txt (one line per secondary run, model and outer
split, in the order of LANGUAGE_MODEL_SECONDARY_RUNS) and kuma/model_revisions.json (the fixed revision
of each model, downloaded by setup_environment.sh). The key is not in the bundle."""

import json
from pathlib import Path
import sys
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from analysis_settings import LANGUAGE_MODEL_SECONDARY_RUNS, LANGUAGE_MODELS  # noqa: E402
from forecasting import paths  # noqa: E402
from forecasting.data.splits import FOLDS, outer_name  # noqa: E402

PACKAGE = paths.GPU_EXCHANGE / "language_model_inputs.bin"
BUNDLE = paths.GPU_EXCHANGE / "kuma_bundle.zip"
KUMA_FILES = ["kuma_run_instructions.md", "kuma_settings.sh", "requirements_kuma.txt", "setup_environment.sh",
              "submit.sh", "kuma_job_array.sbatch", "kuma_main_run.sbatch", "run_secondary_task.py", "pack_results.py"]


def main():
    tasks = [f"{run} {model} {outer_name(fold)}" for run, plan in LANGUAGE_MODEL_SECONDARY_RUNS.items()
             for model in plan["models"] for fold in FOLDS]
    with zipfile.ZipFile(BUNDLE, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(PACKAGE, PACKAGE.name)
        bundle.write(HERE.parents[3] / "report_study" / "large_language_model" / "train_language_model.py",
                     "train_language_model.py")
        for name in KUMA_FILES:  # shell scripts with Unix line ends, whatever the checkout
            bundle.writestr(f"kuma/{name}", (HERE / name).read_bytes().replace(b"\r\n", b"\n"))
        bundle.writestr("kuma/secondary_runs.json", json.dumps(LANGUAGE_MODEL_SECONDARY_RUNS, indent=1) + "\n")
        bundle.writestr("kuma/tasks.txt", "\n".join(tasks) + "\n")
        bundle.writestr("kuma/model_revisions.json", json.dumps(
            {settings["model"]: settings["revision"] for settings in LANGUAGE_MODELS.values()}, indent=1) + "\n")
    print(f"{len(tasks)} tasks -> {BUNDLE}")


if __name__ == "__main__":
    main()
