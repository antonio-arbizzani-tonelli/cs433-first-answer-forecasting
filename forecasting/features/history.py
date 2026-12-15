"""Block H of protocol section 4: the learner's earlier answers, and its extended alternative.

The history of a row is the learner's answers submitted before the exercise was shown."""

import numpy as np
import pandas as pd

from analysis_settings import EXTENDED_HISTORY_RATE_PRIOR, LEARNER_RATE_PRIOR, RECENT_ANSWERS, RECENT_DECAY
from forecasting.data.dataset import history_rows
from forecasting.features.text_utils import word_overlap, word_set


def smoothed_rate(successes, answers, prior=LEARNER_RATE_PRIOR):
    """Smoothed share of full credit minus one half: 0 with no answer."""
    return (successes + prior[0]) / (answers + prior[1]) - 0.5


def history_summaries(table):
    """The 8 summaries: log count and smoothed rate over all earlier answers, the last five,
    the same format and the same lesson."""
    correct = table["correct"].to_numpy(dtype=float)
    formats, lessons = table["exercise_format"].to_numpy(), table["lesson"].to_numpy()
    rows = []
    for i, past in enumerate(history_rows(table)):
        same_lesson = past[lessons[past] == lessons[i]] if lessons[i] else past[:0]
        groups = {"": past, "_last_five": past[-RECENT_ANSWERS:], "_same_format": past[formats[past] == formats[i]],
                  "_same_lesson": same_lesson}
        row = {}
        for suffix, group in groups.items():
            row[f"log_answers{suffix}"] = np.log1p(len(group))
            row[f"success_rate{suffix}"] = smoothed_rate(correct[group].sum(), len(group))
        rows.append(row)
    return pd.DataFrame(rows)


def extended_history(table, texts):
    """The 8 summaries and 13 more: streaks, weighted recent rate, trend, partial credit, timing,
    breadth and the learner's results on similar earlier exercises."""
    correct = table["correct"].to_numpy(dtype=float)
    partial = table["share_of_parts_correct"].to_numpy(dtype=float)
    submitted, shown = table["submitted_at"], table["shown_at"]
    seconds_spent = (submitted - shown).dt.total_seconds().clip(lower=0).to_numpy()
    submitted_hours = (submitted - submitted.min()).dt.total_seconds().to_numpy() / 3600
    shown_hours = (shown - submitted.min()).dt.total_seconds().to_numpy() / 3600
    exercise_words = [word_set(texts[activity]["whole_text"]) for activity in table["activity_id"]]
    rows = []
    for i, past in enumerate(history_rows(table)):
        outcomes = correct[past]
        answers = len(outcomes)
        last = outcomes[-1] if answers else None
        changed = np.flatnonzero(outcomes != last) if answers else []
        streak = answers - changed[-1] - 1 if len(changed) else answers
        decay = RECENT_DECAY ** np.arange(answers)[::-1]
        overlap = np.array([word_overlap(exercise_words[i], exercise_words[j]) for j in past])
        failed = past[outcomes == 0]
        rows.append({
            "last_answer_correct": last - 0.5 if answers else 0.0,
            "log_success_streak": np.log1p(streak) if answers and last == 1 else 0.0,
            "log_failure_streak": np.log1p(streak) if answers and last == 0 else 0.0,
            "success_rate_decayed": smoothed_rate(decay @ outcomes, decay.sum(), EXTENDED_HISTORY_RATE_PRIOR),
            "success_trend_last_three": outcomes[-3:].mean() - outcomes[:-3].mean() if answers >= 6 else 0.0,
            "mean_partial_credit": smoothed_rate(partial[past].sum(), answers, EXTENDED_HISTORY_RATE_PRIOR),
            "mean_partial_credit_when_failed": smoothed_rate(partial[failed].sum(), len(failed),
                                                             EXTENDED_HISTORY_RATE_PRIOR),
            "log_hours_since_last_answer": np.log1p(shown_hours[i] - submitted_hours[past[-1]]) if answers else 0.0,
            "median_log_seconds_per_answer": np.median(np.log1p(seconds_spent[past])) if answers else 0.0,
            "log_distinct_lessons": np.log1p(len(set(table["lesson"].iloc[past]) - {""})),
            "log_distinct_formats": np.log1p(len(set(table["exercise_format"].iloc[past]))),
            "max_word_overlap_with_earlier": overlap.max() if answers else 0.0,
            "success_rate_on_similar_earlier": smoothed_rate(overlap @ outcomes, overlap.sum(),
                                                             EXTENDED_HISTORY_RATE_PRIOR),
        })
    return pd.concat([history_summaries(table), pd.DataFrame(rows)], axis=1)
