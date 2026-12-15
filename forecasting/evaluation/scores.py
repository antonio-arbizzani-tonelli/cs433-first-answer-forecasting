"""The scores of protocol section 3, and paired differences with learner-bootstrap intervals."""

import numpy as np
from sklearn.metrics import roc_auc_score

from analysis_settings import (ACCURACY_THRESHOLD, BOOTSTRAP_DRAWS, CALIBRATION_BINS, P_VALUE_DRAWS,
                               PROBABILITY_CLIP, SEED)


def answer_log_loss(correct, probability):
    """Log loss of every answer."""
    p = np.clip(np.asarray(probability, dtype=float), PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    y = np.asarray(correct, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def answer_brier(correct, probability):
    """Brier score of every answer: the squared gap between forecast and outcome."""
    return (np.asarray(probability, dtype=float) - np.asarray(correct, dtype=float)) ** 2


def calibration_error(correct, probability):
    """Ten equal-width bins: the answer-weighted gap between mean forecast and observed share."""
    bins = np.minimum((np.asarray(probability) * CALIBRATION_BINS).astype(int), CALIBRATION_BINS - 1)
    gap = 0.0
    for b in np.unique(bins):
        inside = bins == b
        gap += inside.sum() * abs(np.mean(probability[inside]) - np.mean(correct[inside]))
    return gap / len(correct)


def auc(correct, probability):
    """None when every answer has the same outcome (the AUC is then undefined)."""
    return float(roc_auc_score(correct, probability)) if 0 < np.mean(correct) < 1 else None


def scores(correct, probability, learners, fits=None):
    """Every score of section 3 on one panel of answers.

    `fits` names the fit that made each forecast, when answers of several fits are pooled (the 5
    outer folds). The AUC is then the mean of the AUC of each fit: a ranking across fits would mix
    their different scales. The other scores pool the answers."""
    correct, probability = np.asarray(correct, dtype=float), np.asarray(probability, dtype=float)
    losses = answer_log_loss(correct, probability)
    codes = np.unique(learners, return_inverse=True)[1]
    per_learner = np.bincount(codes, weights=losses) / np.bincount(codes)
    if fits is None:
        area = auc(correct, probability)
    else:
        fits = np.asarray(fits)
        areas = [auc(correct[fits == fit], probability[fits == fit]) for fit in np.unique(fits)]
        area = None if None in areas else float(np.mean(areas))
    return {
        "answers": len(correct),
        "learners": len(per_learner),
        "log_loss": float(losses.mean()),
        "auc": area,
        "rmse": float(np.sqrt(np.mean((probability - correct) ** 2))),
        "accuracy": float(np.mean((probability >= ACCURACY_THRESHOLD) == correct)),
        "calibration_error": float(calibration_error(correct, probability)),
        "per_learner_log_loss": float(per_learner.mean()),
    }


def learner_bootstrap(correct, first, second, learners, draws=BOOTSTRAP_DRAWS, loss=answer_log_loss):
    """Mean loss of `first` minus `second` (log loss unless `loss` says otherwise), and the same mean in
    `draws` resamples of learners.

    The forecasts are held fixed: the resamples cover which learners were sampled, not the
    variation from refitting the models."""
    difference = loss(correct, first) - loss(correct, second)
    codes = np.unique(learners, return_inverse=True)[1]
    sums, counts = np.bincount(codes, weights=difference), np.bincount(codes)
    draws = np.random.default_rng(SEED).integers(0, len(sums), size=(draws, len(sums)))
    return float(difference.mean()), sums[draws].sum(axis=1) / counts[draws].sum(axis=1)


def paired_difference(correct, first, second, learners, loss=answer_log_loss):
    """The mean difference in log loss (or `loss`) with a 95% interval from resampling learners."""
    mean, resampled = learner_bootstrap(correct, first, second, learners, loss=loss)
    low, high = np.percentile(resampled, [2.5, 97.5])
    return {"difference": mean, "interval_95": [float(low), float(high)]}


def paired_p_value(correct, first, second, learners):
    """Two-sided p-value of the difference, from P_VALUE_DRAWS resamples of learners (protocol section 8)."""
    _, resampled = learner_bootstrap(correct, first, second, learners, P_VALUE_DRAWS)
    below, above = ((1 + np.sum(side)) / (len(resampled) + 1) for side in (resampled <= 0, resampled >= 0))
    return float(min(1.0, 2 * min(below, above)))


def holm(p_values):
    """Holm's step-down adjustment of a list of p-values."""
    order, adjusted, running = np.argsort(p_values), np.empty(len(p_values)), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted.tolist()
