"""The parameters of a learner outside the fitting data (protocol section 7, held-out learners).

Before each answer, the learner's parameters u are re-estimated from the history rows only, the
other parameters of the model fixed:
    minimize  penalty / 2 * |u|^2 + sum over history rows of log loss(offset_j + design_j . u),
by Newton's method. With no history, u = 0: the population value."""

import numpy as np
from scipy.special import expit

from analysis_settings import HELD_OUT_NEWTON


def learner_parameters(offsets, design, correct, penalty):
    """The estimate of u from one learner's history rows."""
    u = np.zeros(design.shape[1])
    for _ in range(HELD_OUT_NEWTON["steps"]):
        p = expit(offsets + design @ u)
        gradient = penalty * u + design.T @ (p - correct)
        hessian = penalty * np.eye(len(u)) + design.T @ (design * (p * (1 - p))[:, None])
        step = np.linalg.solve(hessian, gradient)
        u -= step
        if np.abs(step).max() < HELD_OUT_NEWTON["tolerance"]:
            break
    return u


def held_out_forecasts(history, scored, offsets, design, correct, penalty):
    """Probability of full credit of every scored row, its learner's parameters estimated from the
    row's history. `history` gives the history rows of every row; offsets and design are per row."""
    forecasts = np.empty(len(scored))
    for i, row in enumerate(scored):
        past = history[row]
        u = learner_parameters(offsets[past], design[past], correct[past], penalty)
        forecasts[i] = expit(offsets[row] + design[row] @ u)
    return forecasts
