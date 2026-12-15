"""After the Kuma runs: decrypt the secondary runs' forecasts and store them for their analysis.

Usage: python other_studies/complete_study/language_models/kuma/import_from_kuma.py
Reads data/gpu_exchange/secondary_language_model_forecasts.bin (from Kuma) with the key of
prepare_language_model_package.py. Writes, for each run and model, the outer forecasts of every kind (one
column per kind, empty where a kind did not finish) to
data/forecasts/other_studies/complete_study/step_05_language_model_secondary_runs/RUN/MODEL.csv.gz, the
trained fits' forecasts of their own fitting rows to .../RUN/MODEL_fitting_rows.csv.gz, and the
logs of every task to results/other_studies/complete_study/step_05_tune_model_families/language_models/secondary_runs_log.json."""

from collections import defaultdict
import gzip
import io
import json
from pathlib import Path
import sys

from cryptography.fernet import Fernet
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from forecasting import paths  # noqa: E402

KEY = paths.GPU_EXCHANGE / "key.txt"
RETURNED = paths.GPU_EXCHANGE / "secondary_language_model_forecasts.bin"
FORECASTS = paths.COMPLETE_STUDY_FORECASTS / "step_05_language_model_secondary_runs"
LOG = paths.COMPLETE_STUDY_RESULTS / "step_05_tune_model_families" / "language_models" / "secondary_runs_log.json"


def main():
    returned = json.loads(gzip.decompress(Fernet(KEY.read_bytes()).decrypt(RETURNED.read_bytes())))
    tables, logs = defaultdict(list), {}
    for name, text in returned["files"].items():
        run, model, kind, file = name.split("/")
        split = file.rsplit(".", 1)[0]
        if kind == "logs":
            logs[f"{run} {model} {split}"] = json.loads(text)
        else:
            tables[run, model, kind].append(pd.read_csv(io.StringIO(text)).assign(split=split))
    by_model = defaultdict(dict)
    for (run, model, kind), parts in tables.items():
        by_model[run, model][kind] = pd.concat(parts, ignore_index=True).rename(columns={"forecast": kind})
    for (run, model), kinds in by_model.items():
        folder = FORECASTS / run
        folder.mkdir(parents=True, exist_ok=True)
        fitting_rows = kinds.pop("trained_fitting_rows", None)
        if fitting_rows is not None:
            fitting_rows.rename(columns={"trained_fitting_rows": "forecast"})[["split", "activity_id", "forecast"]] \
                .to_csv(folder / f"{model}_fitting_rows.csv.gz", index=False, compression=paths.REPEATABLE_GZIP)
        outer = None
        for table in kinds.values():
            outer = table if outer is None else outer.merge(table, on=["split", "activity_id"], how="outer",
                                                            validate="one_to_one")
        outer[["split", "activity_id", *kinds]].to_csv(folder / f"{model}.csv.gz", index=False,
                                                       compression=paths.REPEATABLE_GZIP)
        print(run, model, {kind: table["split"].nunique() for kind, table in kinds.items()}, "outer splits")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps({"tasks": logs, "unfinished": returned["missing"]}, indent=1) + "\n", encoding="utf-8")
    print("unfinished tasks:", len(returned["missing"]))


if __name__ == "__main__":
    main()
