"""The four very basic baselines of protocol section 5.

Each reads only the fitting rows' outcomes and, for the learner rate, the scored learner's own
history (answers submitted before the exercise was shown)."""

import numpy as np
import pandas as pd

from analysis_settings import EXERCISE_RATE_PRIOR_WEIGHT, LEARNER_RATE_PRIOR
from forecasting.data.dataset import history_rows


def history_successes(table):
    """For every row, the number of full-credit answers in the learner's history."""
    correct = table["correct"].to_numpy(dtype=float)
    return np.array([correct[past].sum() for past in history_rows(table)])


def forecast(table, fitting, scored, successes_so_far):
    """Forecasts of the four baselines for the scored rows (a DataFrame, one column per baseline).

    A format absent from the fitting rows gets the base rate."""
    fit, score = table[fitting], table[scored]
    base_rate = fit["correct"].mean()
    by_format = fit.groupby("exercise_format")["correct"].mean()
    by_exercise = fit.groupby("exercise_id")["correct"].agg(["sum", "size"])
    exercise = by_exercise.reindex(score["exercise_id"]).fillna(0).to_numpy()
    prior, weight = LEARNER_RATE_PRIOR
    return pd.DataFrame({
        "base_rate": np.full(len(score), base_rate),
        "format_rate": score["exercise_format"].map(by_format).fillna(base_rate).to_numpy(),
        "learner_rate": (successes_so_far[scored] + prior) / (score["earlier_answers"].to_numpy() + weight),
        "exercise_rate": (exercise[:, 0] + EXERCISE_RATE_PRIOR_WEIGHT * base_rate)
                         / (exercise[:, 1] + EXERCISE_RATE_PRIOR_WEIGHT),
    }, index=score.index)
