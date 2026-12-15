"""Block R of protocol section 4: how other learners did on similar exercises, and two alternatives.

Every row, fitting or scored, looks only at the fitting rows of other learners: a learner's own
answers never count as other learners'. Shares are smoothed toward the base rate of the fitting
rows with a prior weight of 3, as the exercise rate of section 5; for the neighbours, a weight is
on the scale of max(0, cosine)^p, where an identical stem weighs 1.

- neighbour outcomes: the k fitting answers (not exercises) with the most similar stem, weighted by
  max(0, cosine)^p. The cosine is taken after subtracting the mean stem vector of the fitting
  rows: without it, any two E5 stems have a cosine near 0.8 and the weights barely differ;
- same-wording prior: the fitting answers to the very same exercise;
- level-matched neighbours: the neighbours, also weighted by how close the other learner's level (smoothed
  success rate before that answer) is to this learner's level."""

import numpy as np
import pandas as pd

from analysis_settings import EXERCISE_RATE_PRIOR_WEIGHT, LEVEL_BANDWIDTH, LEVEL_PRIOR

ROWS_PER_BATCH = 1000  # rows compared at once, to bound memory


def smoothed_share(successes, weight, base_rate):
    return (successes + EXERCISE_RATE_PRIOR_WEIGHT * base_rate) / (weight + EXERCISE_RATE_PRIOR_WEIGHT)


def learner_levels(successes, answers):
    """A learner's smoothed success rate before each answer, for the level-matched neighbours."""
    return (successes + LEVEL_PRIOR[0]) / (answers + LEVEL_PRIOR[1])


def centred_stems(stems, fitting):
    """Stem vectors minus their mean on the fitting rows, rescaled to unit length."""
    centred = stems - stems[fitting].mean(axis=0)
    return centred / np.linalg.norm(centred, axis=1, keepdims=True)


def neighbour_outcomes(stems, learners, correct, fitting, neighbours_k, weight_power, levels=None):
    """Smoothed share of full credit among the neighbours_k most similar fitting answers of other
    learners (each weighted by its cosine to the power weight_power), and the log of their total
    weight. `stems` are the stem vectors of every row; `levels`, if given, also down-weights
    neighbours far in level."""
    stems = centred_stems(stems, fitting)
    candidates = np.flatnonzero(fitting)
    base_rate = correct[candidates].mean()
    success, support = np.empty(len(stems)), np.empty(len(stems))
    for start in range(0, len(stems), ROWS_PER_BATCH):
        batch = np.arange(start, min(start + ROWS_PER_BATCH, len(stems)))
        cosine = stems[batch] @ stems[candidates].T
        cosine[learners[batch][:, None] == learners[candidates][None, :]] = -np.inf  # other learners only
        nearest = np.argpartition(-cosine, neighbours_k, axis=1)[:, :neighbours_k]
        weights = np.maximum(np.take_along_axis(cosine, nearest, axis=1), 0) ** weight_power
        if levels is not None:
            gap = levels[batch][:, None] - levels[candidates][nearest]
            weights = weights * np.exp(-0.5 * (gap / LEVEL_BANDWIDTH) ** 2)
        total = weights.sum(axis=1)
        success[batch] = smoothed_share((weights * correct[candidates][nearest]).sum(axis=1), total, base_rate)
        support[batch] = np.log1p(total)
    return pd.DataFrame({"neighbour_success_rate": success, "log_neighbour_weight": support})


def same_wording_prior(exercises, learners, correct, fitting):
    """Smoothed share of full credit among other learners' fitting answers to the same exercise."""
    fit = pd.DataFrame({"exercise": exercises[fitting], "learner": learners[fitting], "correct": correct[fitting]})
    base_rate = fit["correct"].mean()
    by_exercise = fit.groupby("exercise")["correct"].agg(["sum", "size"])
    by_learner = fit.groupby(["exercise", "learner"])["correct"].agg(["sum", "size"])
    rows = pd.MultiIndex.from_arrays([exercises, learners])
    total = by_exercise.reindex(exercises).fillna(0).to_numpy()
    own = by_learner.reindex(rows).fillna(0).to_numpy()
    successes, answers = total[:, 0] - own[:, 0], total[:, 1] - own[:, 1]
    return pd.DataFrame({"same_wording_success_rate": smoothed_share(successes, answers, base_rate),
                         "log_same_wording_answers": np.log1p(answers)})
