"""Hierarchical item response model with text (protocol section 7), by maximum a posteriori.

logit = intercept + ability of the learner + difficulty of the exercise, with
    ability ~ N(0, tau_ability^2),  difficulty ~ N(x . w, tau_item^2),  w ~ N(0, tau_text^2),
where x are the exercise's text components. An exercise absent from the fitting rows has the
difficulty x . w. A held-out learner's ability is estimated from the history
(held_out_learners.py), with the prior N(0, tau_ability^2)."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from analysis_settings import MAX_ITERATIONS
from forecasting.data.dataset import history_rows
from forecasting.models.held_out_learners import held_out_forecasts


def fit_hierarchical(learners, exercises, correct, text, tau_ability, tau_item, tau_text):
    """Intercept, abilities, difficulties and text weights from coded fitting rows; `text` holds one
    row of components per exercise code."""
    n_learners, n_exercises, n_text = learners.max() + 1, exercises.max() + 1, text.shape[1]
    cuts = np.cumsum([1, n_learners, n_exercises])

    def loss_and_gradient(x):
        intercept, ability, difficulty, w = np.split(x, cuts)
        z = intercept[0] + ability[learners] + difficulty[exercises]
        residual = expit(z) - correct
        gap = difficulty - text @ w
        loss = (np.sum(np.logaddexp(0, z) - correct * z) + np.sum(ability ** 2) / (2 * tau_ability ** 2)
                + np.sum(gap ** 2) / (2 * tau_item ** 2) + np.sum(w ** 2) / (2 * tau_text ** 2))
        gradient = np.concatenate([[residual.sum()],
                                   np.bincount(learners, residual, n_learners) + ability / tau_ability ** 2,
                                   np.bincount(exercises, residual, n_exercises) + gap / tau_item ** 2,
                                   -text.T @ gap / tau_item ** 2 + w / tau_text ** 2])
        return loss, gradient

    start = np.concatenate([[logit(correct.mean())], np.zeros(n_learners + n_exercises + n_text)])
    result = minimize(loss_and_gradient, start, jac=True, method="L-BFGS-B",
                      options={"maxiter": MAX_ITERATIONS["hierarchical"]})
    intercept, _, difficulty, w = np.split(result.x, cuts)
    return intercept[0], difficulty, w


class HierarchicalModel:
    """forecast(split, setting): setting has the three taus, text_components and the logistic's
    encoder and fields."""

    def __init__(self, rows, blocks):
        self.rows, self.blocks = rows, blocks
        self.correct = rows["correct"].to_numpy(dtype=float)
        self.history = history_rows(rows)

    def forecast(self, split, setting):
        _, fitting, scored = split
        text = self.blocks.block("T", split, {**setting, "components_per_field": setting["text_components"]})
        learner_codes, _ = self.rows.loc[fitting, "learner_id"].factorize()
        exercise_codes, exercises = self.rows.loc[fitting, "exercise_id"].factorize()
        first_rows = np.flatnonzero(fitting)[np.unique(exercise_codes, return_index=True)[1]]
        intercept, difficulty, w = fit_hierarchical(learner_codes, exercise_codes, self.correct[fitting],
                                                    text[first_rows], setting["tau_ability"], setting["tau_item"],
                                                    setting["tau_text"])
        code = exercises.get_indexer(self.rows["exercise_id"])
        row_difficulty = text @ w
        row_difficulty[code >= 0] = difficulty[code[code >= 0]]
        ability = np.ones((len(self.rows), 1))  # a held-out learner has one ability, with weight 1 on every row
        return held_out_forecasts(self.history, np.flatnonzero(scored), intercept + row_difficulty, ability,
                                  self.correct, 1 / setting["tau_ability"] ** 2)
