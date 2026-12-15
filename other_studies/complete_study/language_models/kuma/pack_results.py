"""On Kuma, after the job array: check every task of tasks.txt and pack all forecasts and logs into one
encrypted file, secondary_language_model_forecasts.bin, to bring back to the local repository.

Usage (with the key in the environment variable EXCHANGE_KEY):
    python pack_results.py OUTPUT_FOLDER
Prints, for each run and model, the number of outer splits finished out of 5 and lists the unfinished
tasks. No forecast or score is printed. Packs what is finished, even if some tasks are not."""

import gzip
import json
import os
from pathlib import Path
import sys

from cryptography.fernet import Fernet

HERE = Path(__file__).resolve().parent


def main(output_folder):
    output = Path(output_folder)
    plan = json.loads((HERE / "secondary_runs.json").read_text())
    tasks = [line.split() for line in (HERE / "tasks.txt").read_text().splitlines() if line.strip()]
    finished, missing = {}, []
    for run, model, split in tasks:
        folder = output / run / model
        kinds = [*plan[run]["kinds"], *(["trained_fitting_rows"] if "trained" in plan[run]["kinds"] else [])]
        if all((folder / kind / f"{split}.csv").exists() for kind in kinds):
            finished.setdefault(f"{run} {model}", []).append(split)
        else:
            missing.append(f"{run} {model} {split}")
    files = {str(path.relative_to(output).as_posix()): path.read_text()
             for path in sorted(output.glob("*/*/*/*")) if path.suffix in (".csv", ".json")}
    payload = gzip.compress(json.dumps({"files": files, "missing": missing}).encode())
    target = output / "secondary_language_model_forecasts.bin"
    target.write_bytes(Fernet(os.environ["EXCHANGE_KEY"].encode()).encrypt(payload))
    for name in sorted({f"{run} {model}" for run, model, _ in tasks}):
        print(f"{name}: {len(finished.get(name, []))} of 5 outer splits")
    print(f"unfinished tasks: {len(missing)}", *missing, sep="\n  ")
    print(f"{len(files)} files packed -> {target}")


if __name__ == "__main__":
    main(sys.argv[1])
