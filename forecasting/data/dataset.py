"""Read the tables written by step 1, and locate each row's history."""

import functools
import gzip
import json

import numpy as np
import pandas as pd

from forecasting import paths


def first_attempts():
    """One row per graded first attempt, in learner order then time order.

    The test rows have no outcome here: only the test steps read them, through
    forecasting/evaluation/test_forecasts.py."""
    table = pd.read_csv(paths.FIRST_ATTEMPTS, dtype={"development_fold": "Int64", "correct": "Int64",
                                                    "subsection_position": str},
                        keep_default_na=False,
                        na_values={"development_fold": [""], "correct": [""], "share_of_parts_correct": [""]})
    for column in ("submitted_at", "shown_at"):
        table[column] = pd.to_datetime(table[column], utc=True, format="ISO8601")
    return table


def development_rows():
    """The development rows of first_attempts(), with the index 0..n-1: the only rows steps 3 to 6 read."""
    table = first_attempts()
    return table[table["group"] == "development"].reset_index(drop=True)


def exercise_texts():
    """activity_id -> displayed fields of the exercise (whole_text, stem, context, options, ...)."""
    with gzip.open(paths.EXERCISE_TEXTS, "rt", encoding="utf-8") as source:
        return {record["activity_id"]: record for record in map(json.loads, source)}


def lesson_plays():
    """One row per play of a lesson screen: learner_id, lesson, screen, kind, played_at, text."""
    plays = pd.read_csv(paths.LESSON_PLAYS, keep_default_na=False)
    plays["played_at"] = pd.to_datetime(plays["played_at"], utc=True, format="ISO8601")
    return plays


@functools.cache
def new_wording_table():
    """One row per split and scored activity: split, activity_id, new_wording."""
    return pd.read_csv(paths.NEW_WORDING)


def with_new_wording(forecasts):
    """A table with split and activity_id columns, with the new_wording flag added."""
    return forecasts.merge(new_wording_table(), on=["split", "activity_id"], how="left", validate="one_to_one")


def new_wording_rows(split, activity_ids):
    """For each activity: True when it is scored in this split and has new wording."""
    table = new_wording_table()
    part = table[table["split"] == split]
    flags = dict(zip(part["activity_id"], part["new_wording"]))
    return np.array([flags.get(activity, False) for activity in activity_ids], dtype=bool)


def history_rows(table):
    """For every row, the positions of its history rows: the learner's answers submitted before the
    exercise was shown.

    The table must have the index 0..n-1 and be in learner order, then submission order: the
    history of a row is then the `earlier_answers` rows that start at its learner's first row."""
    # Any other order would silently give a row the answers of another learner, or later ones.
    learners = table["learner_id"]
    in_order = (table.index.equals(pd.RangeIndex(len(table)))
                and learners.ne(learners.shift()).sum() == learners.nunique()
                and table.groupby("learner_id")["submitted_at"].is_monotonic_increasing.all())
    if not in_order:
        raise ValueError("history_rows needs the index 0..n-1, each learner's rows together, in submission order")
    starts = (table.index - table.groupby("learner_id").cumcount()).to_numpy()
    return [np.arange(start, start + count) for start, count in zip(starts, table["earlier_answers"])]
