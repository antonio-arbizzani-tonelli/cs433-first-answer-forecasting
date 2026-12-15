"""Logistic matrix factorization of learners × exercises (protocol section 7).

logit = intercept + learner bias + exercise bias + learner factor . exercise factor (K factors),
fitted by L-BFGS on  sum of log losses + penalty / 2 * (every bias and factor squared). An exercise
absent from the fitting rows takes its bias and factor from a ridge regression (same penalty) of
the fitted exercises' biases and factors on their text components. A held-out learner's bias and
factor are estimated from the history (held_out_learners.py)."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import Ridge

from analysis_settings import FACTOR_START_SCALE, MAX_ITERATIONS, SEED
from forecasting.data.dataset import history_rows
from forecasting.models.held_out_learners import held_out_forecasts


def fit_factorization(learners, exercises, correct, factors, penalty, seed=SEED):
    """Intercept, learner biases and factors, exercise biases and factors, from coded fitting rows;
    and whether L-BFGS converged."""
    n_learners, n_exercises = learners.max() + 1, exercises.max() + 1
    sizes = [1, n_learners, n_exercises, n_learners * factors, n_exercises * factors]
    cuts = np.cumsum(sizes)[:-1]

    def unpack(x):
        intercept, learner_bias, exercise_bias, learner_factors, exercise_factors = np.split(x, cuts)
        return (intercept[0], learner_bias, exercise_bias, learner_factors.reshape(n_learners, factors),
                exercise_factors.reshape(n_exercises, factors))

    def loss_and_gradient(x):
        intercept, learner_bias, exercise_bias, learner_factors, exercise_factors = unpack(x)
        logits = (intercept + learner_bias[learners] + exercise_bias[exercises]
                  + (learner_factors[learners] * exercise_factors[exercises]).sum(axis=1))
        residual = expit(logits) - correct
        loss = np.sum(np.logaddexp(0, logits) - correct * logits) + penalty / 2 * np.sum(x[1:] ** 2)
        gradient_learner_factors = np.zeros_like(learner_factors)
        gradient_exercise_factors = np.zeros_like(exercise_factors)
        np.add.at(gradient_learner_factors, learners, residual[:, None] * exercise_factors[exercises])
        np.add.at(gradient_exercise_factors, exercises, residual[:, None] * learner_factors[learners])
        gradient = np.concatenate([[residual.sum()],
                                   np.bincount(learners, residual, n_learners),
                                   np.bincount(exercises, residual, n_exercises),
                                   gradient_learner_factors.ravel(), gradient_exercise_factors.ravel()])
        gradient[1:] += penalty * x[1:]  # the intercept is not penalized
        return loss, gradient

    rng = np.random.default_rng(seed)
    start = np.concatenate([[logit(correct.mean())], np.zeros(n_learners + n_exercises),
                            rng.normal(0, FACTOR_START_SCALE, (n_learners + n_exercises) * factors)])
    result = minimize(loss_and_gradient, start, jac=True, method="L-BFGS-B",
                      options={"maxiter": MAX_ITERATIONS["matrix_factorization"]})
    return unpack(result.x), result.success


class MatrixFactorization:
    """forecast(split, setting): setting has factors, penalty and the logistic's text settings."""

    def __init__(self, rows, blocks, seed=SEED):
        self.rows, self.blocks, self.seed = rows, blocks, seed
        self.converged = []  # one flag per fit
        self.correct = rows["correct"].to_numpy(dtype=float)
        self.history = history_rows(rows)

    def forecast(self, split, setting):
        _, fitting, scored = split
        factors, penalty = setting["factors"], setting["penalty"]
        learner_codes, _ = self.rows.loc[fitting, "learner_id"].factorize()
        exercise_codes, exercises = self.rows.loc[fitting, "exercise_id"].factorize()
        (intercept, _, exercise_bias, _, exercise_factors), converged = fit_factorization(
            learner_codes, exercise_codes, self.correct[fitting], factors, penalty, self.seed)
        self.converged.append(converged)
        fitted_exercise_parameters = np.column_stack([exercise_bias, exercise_factors])
        text = self.blocks.block("T", split, setting)
        fitted = np.flatnonzero(fitting)
        first_rows = fitted[np.unique(exercise_codes, return_index=True)[1]]
        from_text = Ridge(alpha=penalty).fit(text[first_rows], fitted_exercise_parameters)
        code = exercises.get_indexer(self.rows["exercise_id"])
        known = code >= 0
        exercise_parameters = from_text.predict(text)
        exercise_parameters[known] = fitted_exercise_parameters[code[known]]

        # a held-out learner: one bias (weight 1) and one factor vector (weights: the exercise factors)
        offsets = intercept + exercise_parameters[:, 0]
        design = np.column_stack([np.ones(len(self.rows)), exercise_parameters[:, 1:]])
        return held_out_forecasts(self.history, np.flatnonzero(scored), offsets, design, self.correct, penalty)
