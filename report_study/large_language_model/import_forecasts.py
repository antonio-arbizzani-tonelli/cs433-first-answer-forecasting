"""Locally: read the large language model's runs back from the GPUs, check them, and write the
forecast tables of the report study (report_study/large_language_model/README.md).

  python report_study/large_language_model/import_forecasts.py choose RUNS_FOLDER
      the setting chosen in each outer fold whose inner splits are all in, then, once the 20 outer fits
      are in, the final setting: the settings the controls and the test run need. Writes nothing.
  python report_study/large_language_model/import_forecasts.py development RUNS_FOLDER
      every_setting.csv.gz (the 4 settings on the 25 splits) and controls.csv.gz (each control, and the
      second seed, in on all 5 folds).
  python report_study/large_language_model/import_forecasts.py test RUNS_FOLDER
      test.csv.gz and, from the fit with the second seed, test_second_seed.csv.gz, only when step 8 runs: it
      decrypts the test package, under its own key. It also decrypts the LoRA weights of the first seed's
      test fit (adapter.bin) into data/trained_models/language_model/ (adapter_config.json and
      adapter_model.safetensors): the trained model of step 8.

RUNS_FOLDER holds the runs as they come back, at any depth: the encrypted parts, parts/<condition>/<split>.bin,
and the configurations, signatures/<signature>.json. A part is accepted only if its signature is the hash of
a configuration that names the package sent, the model's revision and the recipe of analysis_settings.py
(with the second seed for the part second_seed),
and if it holds one probability for each of its rows, in the package's order. Anything else stops the import.

Writes to data/forecasts/report_study/language_model/ (not in Git) and the log of the runs (times, GPUs,
libraries, configurations; no forecast) to results/report_study/large_language_model/."""

import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path
import sys

from cryptography.fernet import Fernet
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis_settings import (LARGE_LANGUAGE_MODEL, LARGE_LANGUAGE_MODEL_GRID,  # noqa: E402
                               LARGE_LANGUAGE_MODEL_SECOND_SEED)
from forecasting import paths  # noqa: E402
from forecasting.data import dataset  # noqa: E402
from forecasting.data.splits import FOLDS, inner_splits, outer_name, outer_split  # noqa: E402
from forecasting.evaluation import test_forecasts  # noqa: E402
from forecasting.models.families import ALL_FOLDS  # noqa: E402
from forecasting.models.report_models import (LANGUAGE_MODEL_CONTROLS, LANGUAGE_MODEL_FORECASTS,  # noqa: E402
                                              LANGUAGE_MODEL_SETTINGS, LANGUAGE_MODEL_TEST,
                                              LANGUAGE_MODEL_TEST_SECOND_SEED,
                                              LanguageModelForecasts, tune_report_model)

PACKAGES = {"development": ("language_model_inputs.bin", "key.txt"),
            "test": ("language_model_test_inputs.bin", "test_key.txt")}
# trained: the fit's forecasts of its scored rows; fitting_rows: the same fit's forecasts of its own fitting
# rows; shuffled_texts: a fit with the exercise texts shuffled among exercises; zero_shot: no fit;
# second_seed: the trained fit again with LARGE_LANGUAGE_MODEL_SECOND_SEED.
CONDITIONS = ("trained", "fitting_rows", "shuffled_texts", "zero_shot", "second_seed")
CONTROLS = ("zero_shot", "shuffled_texts", "second_seed", "fitting_rows")
FIXED_RECIPE = ("weight_decay", "epochs", "effective_batch")
RUNS_LOG = paths.REPORT_STUDY_RESULTS / "large_language_model" / "runs.json"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_package(kind):
    package_file, key_file = (paths.GPU_EXCHANGE / name for name in PACKAGES[kind])
    cipher = Fernet(key_file.read_bytes())
    package = json.loads(gzip.decompress(cipher.decrypt(package_file.read_bytes())))
    return package, sha256(package_file.read_bytes()), cipher


def expected_rows(package):
    """{(condition, split): activity ids of the rows a part forecasts, in the package's order}."""
    folds = np.array([row["fold"] for row in package["rows"]])
    ids = np.array([str(row["activity_id"]) for row in package["rows"]])
    result = {}
    for split in package["splits"]:
        scored = ids[folds == split["scored_fold"]].tolist()
        result[("trained", split["name"])] = scored
        if split["name"] == "test":
            result[("second_seed", split["name"])] = scored
        if split["name"].startswith("outer"):
            result[("fitting_rows", split["name"])] = ids[np.isin(folds, split["fitting_folds"])].tolist()
            result[("shuffled_texts", split["name"])] = scored
            result[("zero_shot", split["name"])] = scored
            result[("second_seed", split["name"])] = scored
    return result


def read_configurations(folder):
    configurations = {}
    for path in folder.rglob("*.json"):
        if path.parent.name == "signatures":
            configuration = json.loads(path.read_text(encoding="utf-8"))
            signature = sha256(json.dumps(configuration, sort_keys=True).encode())
            if signature != path.stem:
                raise ValueError(f"{path}: the configuration does not hash to its signature.")
            configurations[signature] = configuration
    return configurations


def setting_of(configuration, condition, package_hash):
    """The part's setting, after checking its configuration against the package and analysis_settings.py."""
    recipe = configuration["recipe"]
    context = recipe["context_tokens"]
    problems = [name for name, ok in (
        ("input", configuration["input"] == package_hash),
        ("revision", configuration["revision"] == LARGE_LANGUAGE_MODEL["revision"]),
        ("context_tokens", context in LARGE_LANGUAGE_MODEL_GRID["context_tokens"]),
        ("answer_words", tuple(recipe["answer_words"]) == LARGE_LANGUAGE_MODEL["answer_words"]),
        *((name, recipe[name] == LARGE_LANGUAGE_MODEL[name]) for name in FIXED_RECIPE),
        ("seed", recipe["seed"] == (LARGE_LANGUAGE_MODEL_SECOND_SEED if condition == "second_seed"
                                    else LARGE_LANGUAGE_MODEL["seed"])),
    ) if not ok]
    if condition != "zero_shot":
        problems += [name for name, ok in (
            ("learning_rate", recipe["learning_rate"] in LARGE_LANGUAGE_MODEL_GRID["learning_rate"]),
            ("micro_batch", recipe["micro_batch"] == LARGE_LANGUAGE_MODEL["micro_batch"].get(context)),
            ("lora", (configuration["lora_rank"], configuration["lora_alpha"])
             == (LARGE_LANGUAGE_MODEL["lora_rank"], LARGE_LANGUAGE_MODEL["lora_alpha"]))) if not ok]
    if problems:
        raise ValueError(f"The configuration differs from the package or the recipe in: {', '.join(problems)}.")
    return (context,) if condition == "zero_shot" else (context, recipe["learning_rate"])


def read_parts(folder, kind):
    """{(condition, split, setting): forecast Series by activity}, and the log of every part."""
    package, package_hash, cipher = read_package(kind)
    local = dataset.development_rows() if kind == "development" else dataset.first_attempts()
    if [str(row["activity_id"]) for row in package["rows"]] != local["activity_id"].astype(str).tolist():
        raise ValueError("The package's rows differ from the local rows: prepare the package again.")
    expected = expected_rows(package)
    configurations = read_configurations(folder)
    parts, log = {}, []
    for path in sorted(folder.rglob("*.bin")):
        if path.parent.parent.name != "parts":
            continue
        record = json.loads(gzip.decompress(cipher.decrypt(path.read_bytes())))
        condition, split = record["part"]
        where = f"{path.relative_to(folder)} ({condition}, {split})"
        if (condition, split) not in expected:
            raise ValueError(f"{where}: no such part in the {kind} package.")
        if record["signature"] not in configurations:
            raise ValueError(f"{where}: no configuration for signature {record['signature']}.")
        configuration = configurations[record["signature"]]
        setting = setting_of(configuration, condition, package_hash)
        forecast = pd.read_csv(io.StringIO(record["forecast"]), dtype={"activity_id": str})
        if list(forecast.columns) != ["activity_id", "forecast"]:
            raise ValueError(f"{where}: the forecast's columns are not activity_id, forecast.")
        values = forecast["forecast"].to_numpy(dtype=float)
        if forecast["activity_id"].tolist() != expected[(condition, split)] or not (
                np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()):
            raise ValueError(f"{where}: not one probability for each of the part's rows, in the package's order.")
        key = (condition, split, setting)
        series = pd.Series(values, index=forecast["activity_id"])
        if key in parts and not parts[key].equals(series):
            raise ValueError(f"{where}: two different forecasts of the same part and setting.")
        parts[key] = series
        detail = record.get("diagnostics", {})
        log.append({"condition": condition, "split": split, "setting": list(setting), "rows": len(series),
                    "signature": record["signature"], "seconds": detail.get("seconds"), "gpus": detail.get("gpus"),
                    "peak_gpu_memory_gb_per_device": detail.get("peak_gpu_memory_gb_per_device"),
                    "lora_targets": len(detail.get("lora_targets", [])), "versions": detail.get("versions")})
    used = {item["signature"] for item in log}
    return parts, {"parts": log, "configurations": {s: c for s, c in configurations.items() if s in used}}


def every_setting_table(parts):
    """The trained forecasts in the columns of every_setting.csv.gz (whatever splits are in)."""
    pieces = [pd.DataFrame({"split": split, "activity_id": series.index, "context_tokens": setting[0],
                            "learning_rate": setting[1], "forecast": series.to_numpy()})
              for (condition, split, setting), series in sorted(parts.items()) if condition == "trained"]
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(
        columns=["split", "activity_id", "context_tokens", "learning_rate", "forecast"])


def all_settings_in(table, splits):
    present = set(zip(table["split"], table["context_tokens"], table["learning_rate"]))
    return all((name, context, rate) in present for name, _, _ in splits
               for context in LARGE_LANGUAGE_MODEL_GRID["context_tokens"]
               for rate in LARGE_LANGUAGE_MODEL_GRID["learning_rate"])


def choices(table, rows):
    """{outer split: chosen setting} for the folds whose 4 inner splits hold every setting, and
    {ALL_FOLDS: final setting} once the 5 outer splits do: the rule of steps 5 and 6."""
    family = LanguageModelForecasts(rows, table)
    result = {}
    for outer in FOLDS:
        splits = inner_splits(rows, outer)
        if all_settings_in(table, splits):
            result[outer_name(outer)] = tune_report_model("language_model", family, rows, splits)[1]
    splits = [outer_split(rows, outer) for outer in FOLDS]
    if all_settings_in(table, splits):
        result[ALL_FOLDS] = tune_report_model("language_model", family, rows, splits)[1]
    return {name: {key: value.item() if hasattr(value, "item") else value for key, value in setting.items()}
            for name, setting in result.items()}


def controls_table(parts, chosen):
    """The controls that are in on the 5 outer splits, each at the setting chosen in the fold, and the
    list of the parts still missing. A control enters only with all 5 folds."""
    pieces, missing = [], []
    for control in CONTROLS:
        keys = {}
        for outer in FOLDS:
            split = outer_name(outer)
            setting = (chosen[split]["context_tokens"], chosen[split]["learning_rate"])
            keys[split] = (control, split, setting[:1] if control == "zero_shot" else setting)
        absent = [f"{control} {split} at {key[2]}" for split, key in keys.items() if key not in parts]
        missing += absent
        if not absent:
            pieces += [pd.DataFrame({"split": split, "activity_id": parts[key].index, "control": control,
                                     "forecast": parts[key].to_numpy()}) for split, key in keys.items()]
    return (pd.concat(pieces, ignore_index=True) if pieces else None), missing


def save(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, compression=paths.REPEATABLE_GZIP)
    print(f"{len(table)} rows -> {path}")


def save_log(kind, log):
    runs = json.loads(RUNS_LOG.read_text(encoding="utf-8")) if RUNS_LOG.exists() else {}
    runs[kind] = log
    RUNS_LOG.parent.mkdir(parents=True, exist_ok=True)
    RUNS_LOG.write_text(json.dumps(runs, indent=1) + "\n", encoding="utf-8")


def save_adapter(folder, cipher):
    """The first seed's LoRA weights: PEFT's adapter files, packed in a tar.gz and encrypted on the GPUs."""
    found = list(folder.rglob("adapter.bin"))
    if len(found) != 1:
        raise ValueError(f"{len(found)} files adapter.bin in {folder}: expected the first seed's only.")
    target = paths.TRAINED_MODELS / "language_model"
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(cipher.decrypt(found[0].read_bytes())), mode="r:gz") as archive:
        archive.extractall(target, filter="data")
    print(f"LoRA weights -> {target}")


def main(command, folder):
    rows = dataset.development_rows()
    if command == "test":
        if test_forecasts.saved("report study"):
            sys.exit("The test forecasts of the report study are saved: the language model's are not imported again.")
        final = choices(pd.read_csv(LANGUAGE_MODEL_SETTINGS, dtype={"activity_id": str}), rows)[ALL_FOLDS]
        parts, log = read_parts(folder, "test")
        setting = (final["context_tokens"], final["learning_rate"])
        if ("trained", "test", setting) not in parts:
            raise ValueError(f"No test run at the final setting {final}.")
        for condition, path in (("trained", LANGUAGE_MODEL_TEST), ("second_seed", LANGUAGE_MODEL_TEST_SECOND_SEED)):
            key = (condition, "test", setting)
            if key in parts:
                save(pd.DataFrame({"activity_id": parts[key].index, "forecast": parts[key].to_numpy()}), path)
            else:
                print(f"No {condition} test run: {path.name} is not written.")
        save_adapter(folder, read_package("test")[2])
        save_log("test", log)
        return
    parts, log = read_parts(folder, "development")
    table = every_setting_table(parts)
    chosen = choices(table, rows)
    print(json.dumps(chosen, indent=1))
    if command == "choose":
        return
    if not all_settings_in(table, [split for outer in FOLDS for split in
                                   (*inner_splits(rows, outer), outer_split(rows, outer))]):
        raise ValueError("every_setting.csv.gz needs the 4 settings on the 25 splits; see `choose` for what is in.")
    save(table, LANGUAGE_MODEL_SETTINGS)
    controls, missing = controls_table(parts, chosen)
    if controls is not None:
        save(controls, LANGUAGE_MODEL_CONTROLS)
    if missing:
        print("Control parts not yet in: " + "; ".join(missing))
    save_log("development", log)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("choose", "development", "test"):
        sys.exit(__doc__)
    LANGUAGE_MODEL_FORECASTS.mkdir(parents=True, exist_ok=True)
    main(sys.argv[1], Path(sys.argv[2]))
