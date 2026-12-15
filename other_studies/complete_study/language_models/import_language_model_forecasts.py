"""After a GPU run: decrypt one language model's forecasts and store them where the next step reads them.

Usage: python other_studies/complete_study/language_models/import_language_model_forecasts.py MODEL [test]
- Development run: reads data/gpu_exchange/MODEL_forecasts.bin (returned from Kuma) with
  the key of prepare_language_model_package.py. Writes the forecasts of the 25 splits to
  data/forecasts/other_studies/complete_study/step_05_tune_model_families/MODEL.csv.gz, where step 5
  reads them, the two controls to .../step_05_language_model_controls/MODEL.csv.gz, and the run log
  (model revision, GPU, library versions, seconds per split) to
  results/other_studies/complete_study/step_05_tune_model_families/language_models/.
- Test run (test): reads data/gpu_exchange/test/MODEL_forecasts.bin with the test key. Writes the
  test forecasts to .../step_08_score_the_test/language_models/MODEL.csv.gz, where step 8 reads them,
  and the run log to results/other_studies/complete_study/step_08_score_the_test/language_models/."""

import gzip
import io
import json
from pathlib import Path
import sys

from cryptography.fernet import Fernet
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from forecasting import paths  # noqa: E402
from forecasting.data import dataset  # noqa: E402

FAMILY_FORECASTS = paths.COMPLETE_STUDY_FORECASTS / "step_05_tune_model_families"
CONTROL_FORECASTS = paths.COMPLETE_STUDY_FORECASTS / "step_05_language_model_controls"
LOGS = paths.COMPLETE_STUDY_RESULTS / "step_05_tune_model_families" / "language_models"
TEST_FORECASTS = paths.COMPLETE_STUDY_FORECASTS / "step_08_score_the_test" / "language_models"
TEST_LOGS = paths.COMPLETE_STUDY_RESULTS / "step_08_score_the_test" / "language_models"


def run_table(files):
    """One row per split and scored activity, from the CSV text of each split."""
    return pd.concat([pd.read_csv(io.StringIO(text)).assign(split=split) for split, text in files.items()],
                     ignore_index=True)[["split", "activity_id", "forecast"]]


def check(forecasts, expected):
    """Every split has one forecast per scored row ({split: activity ids}), each a probability: a split
    cut short (a session stopped while writing) or a fit that diverged (not-a-number) stops here."""
    for run, files in forecasts.items():
        for split, table in run_table(files).groupby("split"):
            if set(table["activity_id"]) != expected(split) or len(table) != len(expected(split)) \
                    or not table["forecast"].between(0, 1).all():
                raise ValueError(f"{run} {split}: {len(table)} rows of {len(expected(split))}, or forecasts that are "
                                 "not probabilities. Delete this split's CSV and run the model again.")


def read_returned(path, key):
    returned = json.loads(gzip.decompress(Fernet(key.read_bytes()).decrypt(path.read_bytes())))
    return returned["forecasts"], returned["log"]


def write_log(log, folder, model):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{model}_run_log.json").write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8")


def import_development_run(model):
    forecasts, log = read_returned(paths.GPU_EXCHANGE / f"{model}_forecasts.bin", paths.GPU_EXCHANGE / "key.txt")
    rows = dataset.development_rows()
    by_fold = {fold: set(part["activity_id"]) for fold, part in rows.groupby(rows["development_fold"].astype(int))}
    check(forecasts, lambda split: by_fold[int(split.split("_")[-1])])
    FAMILY_FORECASTS.mkdir(parents=True, exist_ok=True)
    run_table(forecasts["trained"]).to_csv(FAMILY_FORECASTS / f"{model}.csv.gz", index=False,
                                           compression=paths.REPEATABLE_GZIP)
    controls = run_table(forecasts["shuffled_texts"]).rename(columns={"forecast": "shuffled_texts"}).merge(
        run_table(forecasts["zero_shot"]).rename(columns={"forecast": "zero_shot"}), on=["split", "activity_id"],
        validate="one_to_one")
    CONTROL_FORECASTS.mkdir(parents=True, exist_ok=True)
    controls.to_csv(CONTROL_FORECASTS / f"{model}.csv.gz", index=False, compression=paths.REPEATABLE_GZIP)
    write_log(log, LOGS, model)
    print({run: len(files) for run, files in forecasts.items()})


def import_test_run(model):
    forecasts, log = read_returned(paths.GPU_EXCHANGE / "test" / f"{model}_forecasts.bin",
                                   paths.GPU_EXCHANGE / "test_key.txt")
    table = dataset.first_attempts()
    test_ids = set(table.loc[table["group"] == "test", "activity_id"])
    if list(forecasts["trained"]) != ["test"]:
        raise ValueError("The returned file holds no test run: was it made with the test package?")
    check({"trained": forecasts["trained"]}, lambda split: test_ids)
    TEST_FORECASTS.mkdir(parents=True, exist_ok=True)
    run_table(forecasts["trained"])[["activity_id", "forecast"]].to_csv(
        TEST_FORECASTS / f"{model}.csv.gz", index=False, compression=paths.REPEATABLE_GZIP)
    write_log(log, TEST_LOGS, model)
    print(f"{model}: {len(test_ids)} test forecasts")


if __name__ == "__main__":
    if sys.argv[2:] == ["test"]:
        import_test_run(sys.argv[1])
    else:
        import_development_run(sys.argv[1])
