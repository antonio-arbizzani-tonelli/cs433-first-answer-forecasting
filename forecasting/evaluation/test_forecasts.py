"""The test, shared by both studies: the only reader of the test outcomes, and the lock on the scores.

Each study's step 8 saves its test forecasts with their SHA-256 before any score exists, once: they are
never written again. The test is opened once, for both studies: neither study scores the test before
both have saved their forecasts, and a score is computed only while both files still match their SHA-256."""

import hashlib
import json
import sys

import pandas as pd

from forecasting import paths
from forecasting.data import dataset

FORECASTS = {"report study": paths.REPORT_STUDY_FORECASTS / "step_08_score_the_test" / "test_forecasts.csv.gz",
             "complete study": paths.COMPLETE_STUDY_FORECASTS / "step_08_score_the_test" / "test_forecasts.csv.gz"}
HASHES = {"report study": paths.REPORT_STUDY_RESULTS / "step_08_score_the_test" / "test_forecasts_sha256.json",
          "complete study": paths.COMPLETE_STUDY_RESULTS / "step_08_score_the_test" / "test_forecasts_sha256.json"}


def first_attempts_with_test_outcomes():
    """Development and test rows in learner and submission order, the test outcomes (full and partial
    credit) filled in: a forecast of a test answer reads the same learner's earlier answers and outcomes."""
    table = dataset.first_attempts()
    outcomes = pd.read_csv(paths.TEST_OUTCOMES).set_index("activity_id")
    test = table["group"] == "test"
    for column in ("correct", "share_of_parts_correct"):
        table.loc[test, column] = table.loc[test, "activity_id"].map(outcomes[column]).to_numpy()
    return table


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def saved(study):
    """Whether the study's test forecasts and their SHA-256 are saved."""
    return HASHES[study].exists()


def save(forecasts, study):
    """Write the study's test forecasts (one row per test answer, one column per model) and their SHA-256,
    once, after checking that every test answer has a probability from every model."""
    if saved(study) or FORECASTS[study].exists():
        sys.exit(f"The test forecasts of the {study} are already saved: they are made once and never replaced.")
    table = dataset.first_attempts()
    values = forecasts.drop(columns="activity_id")
    if forecasts["activity_id"].tolist() != table.loc[table["group"] == "test", "activity_id"].tolist() \
            or not values.apply(lambda column: column.between(0, 1)).all().all():
        sys.exit(f"Nothing is saved: the {study}'s test forecasts are not one probability per model for each test "
                 "answer, in order.")
    target = FORECASTS[study]
    target.parent.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(target, index=False, compression=paths.REPEATABLE_GZIP)
    HASHES[study].parent.mkdir(parents=True, exist_ok=True)
    HASHES[study].write_text(json.dumps({target.name: sha256(target)}, indent=1) + "\n", encoding="utf-8")


def read_for_scoring(study):
    """The study's test forecasts, only once both studies have saved theirs and neither has changed since."""
    missing = [name for name in HASHES if not saved(name)]
    if missing:
        sys.exit(f"Nothing is scored: the test forecasts of the {' and the '.join(missing)} are not saved yet. "
                 "The test is scored only once both studies have saved theirs.")
    for name, path in HASHES.items():
        if not FORECASTS[name].exists():
            sys.exit(f"Nothing is scored: the test forecasts of the {name} are missing from data/. Fetch the data "
                     "archive (docs/DATA.md, section 8).")
        if sha256(FORECASTS[name]) != json.loads(path.read_text(encoding="utf-8"))[FORECASTS[name].name]:
            sys.exit(f"Nothing is scored: the test forecasts of the {name} differ from those whose SHA-256 "
                     "was written.")
    return pd.read_csv(FORECASTS[study])
