"""Before a GPU run: the minimal data of the language models, encrypted.

Two packages:
  python report_study/large_language_model/prepare_language_model_package.py
    the development package of step 5: every development row, then the 25 splits. No test row.
  python report_study/large_language_model/prepare_language_model_package.py test
    the test package of step 8, written only when step 8 runs: the development rows and the test rows,
    whose full credit a test row's prompt shows among the learner's earlier exercises; one split, fitted
    on every development row, that forecasts the test rows. It has its own key.

Each row holds only what the language models read: activity, learner (pseudonymous), fold (0 for a
test row), format, displayed text, number of earlier answers and full credit. Then come the splits
and the recipe of analysis_settings.py. The package is encrypted with a random key (Fernet: AES
with an authentication code), kept in data/gpu_exchange/; the forecasts come back encrypted with the
same key.

Writes to data/gpu_exchange/ (not in Git): the package (language_model_inputs.bin or
language_model_test_inputs.bin) and its key (key.txt or test_key.txt)."""

import gzip
import json
from pathlib import Path
import sys

from cryptography.fernet import Fernet

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis_settings import LANGUAGE_MODEL_RECIPE, LANGUAGE_MODELS  # noqa: E402
from forecasting import paths  # noqa: E402
from forecasting.data import dataset  # noqa: E402
from forecasting.data.splits import FOLDS, inner_name, outer_name  # noqa: E402
from forecasting.evaluation.test_forecasts import first_attempts_with_test_outcomes  # noqa: E402

FILES = {"development": {"package": "language_model_inputs.bin", "key": "key.txt"},
         "test": {"package": "language_model_test_inputs.bin", "key": "test_key.txt"}}
TEST_FOLD = 0


def development_splits():
    """The 25 splits by fold: the outer split of each fold, then its 4 inner splits."""
    result = []
    for outer in FOLDS:
        result.append({"name": outer_name(outer), "scored_fold": outer,
                       "fitting_folds": [f for f in FOLDS if f != outer]})
        for inner in FOLDS:
            if inner != outer:
                result.append({"name": inner_name(outer, inner), "scored_fold": inner,
                               "fitting_folds": [f for f in FOLDS if f not in (outer, inner)]})
    return result


def package_rows(table):
    texts = dataset.exercise_texts()
    return [{"activity_id": row.activity_id, "learner_id": row.learner_id,
             "fold": TEST_FOLD if row.group == "test" else int(row.development_fold),
             "format": row.exercise_format.replace("_", " "), "text": texts[row.activity_id]["whole_text"],
             "earlier_answers": int(row.earlier_answers), "correct": int(row.correct)}
            for row in table.itertuples()]


def main(kind):
    if kind == "test":
        rows = package_rows(first_attempts_with_test_outcomes())
        splits = [{"name": "test", "scored_fold": TEST_FOLD, "fitting_folds": list(FOLDS)}]
    else:
        rows, splits = package_rows(dataset.development_rows()), development_splits()
    package = {"rows": rows, "splits": splits, "models": LANGUAGE_MODELS, "recipe": LANGUAGE_MODEL_RECIPE}
    files = {name: paths.GPU_EXCHANGE / file for name, file in FILES[kind].items()}
    if files["package"].exists():
        sys.exit(f"{files['package']} exists and is kept: the GPU runs are signed with its SHA-256, which a new "
                 "package (new random bytes) would change. Delete it only to start every run again.")
    paths.GPU_EXCHANGE.mkdir(parents=True, exist_ok=True)
    if not files["key"].exists():
        files["key"].write_bytes(Fernet.generate_key())
    payload = gzip.compress(json.dumps(package).encode("utf-8"))
    files["package"].write_bytes(Fernet(files["key"].read_bytes()).encrypt(payload))
    print(f"{len(rows)} rows, {len(splits)} splits -> {files['package']}\nKey: {files['key']}")


if __name__ == "__main__":
    main("test" if sys.argv[1:] == ["test"] else "development")
