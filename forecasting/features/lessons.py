"""Block L of protocol section 4: the lesson screens the learner played before the exercise was shown.

The plays come from the table written by step 1 (docs/DATA.md)."""

import numpy as np
import pandas as pd

from forecasting.data.dataset import history_rows, lesson_plays
from forecasting.features.text_utils import word_overlap, word_set


def lesson_features(table, texts):
    """The 13 lesson features of every row, from the plays before the exercise was shown."""
    plays = lesson_plays()
    plays = plays[plays["learner_id"].isin(set(table["learner_id"]))].copy()
    plays["words"] = [word_set(text) for text in plays["text"]]
    by_learner = dict(tuple(plays.groupby("learner_id")))
    empty = plays.iloc[:0]
    correct = table["correct"].to_numpy(dtype=float)
    submitted = table["submitted_at"]
    rows = []
    for row, past in zip(table.itertuples(), history_rows(table)):
        mine = by_learner.get(row.learner_id, empty)
        seen = mine[mine["played_at"] < row.shown_at]
        failures = past[correct[past] == 0]
        since_answer = seen[seen["played_at"] > submitted.iloc[past[-1]]] if len(past) else seen
        since_failure = seen[seen["played_at"] > submitted.iloc[failures[-1]]] if len(failures) else empty
        text = seen[seen["kind"] == "text"].drop_duplicates("screen")
        exercise_words = word_set(texts[row.activity_id]["whole_text"])
        overlaps = np.array([word_overlap(exercise_words, screen) for screen in text["words"]])
        same_lesson = (text["lesson"] == row.lesson).to_numpy() if row.lesson else np.zeros(len(text), bool)
        seen_words = set().union(*text["words"])
        rows.append({
            **{f"log_{kind}_screens": np.log1p(seen.loc[seen["kind"] == kind, "screen"].nunique())
               for kind in ("text", "video", "diagram", "image")},
            "log_plays": np.log1p(len(seen)),
            "no_screen_yet": float(seen.empty),
            "log_hours_since_last_screen": 0.0 if seen.empty else
            np.log1p((row.shown_at - seen["played_at"].iloc[-1]).total_seconds() / 3600),
            "log_same_lesson_screens":
                np.log1p(seen.loc[seen["lesson"] == row.lesson, "screen"].nunique()) if row.lesson else 0.0,
            "log_screens_since_last_answer": np.log1p(since_answer["screen"].nunique()),
            "log_screens_since_last_failure": np.log1p(since_failure["screen"].nunique()),
            "max_word_overlap_with_text_screens": overlaps.max() if len(overlaps) else 0.0,
            "max_word_overlap_with_same_lesson_screens": overlaps[same_lesson].max() if same_lesson.any() else 0.0,
            "share_of_exercise_words_seen_in_lessons":
                len(exercise_words & seen_words) / len(exercise_words) if exercise_words else 0.0,
        })
    return pd.DataFrame(rows)
