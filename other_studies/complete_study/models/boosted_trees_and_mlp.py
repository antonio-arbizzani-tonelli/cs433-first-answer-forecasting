"""Gradient-boosted trees and an MLP with one hidden layer on an input set of the blocks (protocol
section 7), from scikit-learn."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

from analysis_settings import GRIDS, MAX_ITERATIONS, SEED
from forecasting.models.tuning import setting_key


def boosted_trees_forecasts(inputs, correct, fitting, scored, leaves, learning_rate, stages):
    """{iterations: forecasts of the scored rows} for each stage, grown in one fit (warm start)."""
    model = HistGradientBoostingClassifier(max_leaf_nodes=leaves, learning_rate=learning_rate, early_stopping=False,
                                           warm_start=True, random_state=SEED)
    forecasts = {}
    for iterations in stages:
        model.set_params(max_iter=iterations)
        model.fit(inputs[fitting], np.asarray(correct)[fitting].astype(int))
        forecasts[iterations] = model.predict_proba(inputs[scored])[:, 1]
    return forecasts


def mlp_forecast(inputs, correct, fitting, scored, width, alpha, seed=SEED):
    """The forecasts, and whether the fit converged before the iteration limit."""
    model = MLPClassifier(hidden_layer_sizes=(width,), alpha=alpha, solver="lbfgs", max_iter=MAX_ITERATIONS["mlp"],
                          random_state=seed)
    model.fit(inputs[fitting], np.asarray(correct)[fitting].astype(int))
    return model.predict_proba(inputs[scored])[:, 1], model.n_iter_ < MAX_ITERATIONS["mlp"]


class BoostedTreesFamily:
    """forecast(split, setting): every number of iterations of the grid is read from one fit."""

    def __init__(self, blocks):
        self.blocks = blocks
        self.staged = {}  # (split, other settings) -> {iterations: forecasts}

    def forecast(self, split, setting):
        name, fitting, scored = split
        key = (name, setting_key({k: v for k, v in setting.items() if k != "iterations"}))
        if setting["iterations"] not in self.staged.get(key, {}):
            stages = sorted({*GRIDS["boosted_trees"]["iterations"], setting["iterations"]})
            self.staged[key] = boosted_trees_forecasts(self.blocks.inputs(split, setting), self.blocks.correct,
                                                       fitting, scored, setting["leaves"], setting["learning_rate"],
                                                       stages)
        return self.staged[key][setting["iterations"]]


class MLPFamily:
    """A one-hidden-layer neural network (scikit-learn MLPClassifier) on the same input blocks as
    logistic regression."""

    def __init__(self, blocks, seed=SEED):
        self.blocks, self.seed = blocks, seed
        self.converged = []  # one flag per fit

    def forecast(self, split, setting):
        _, fitting, scored = split
        forecasts, converged = mlp_forecast(self.blocks.inputs(split, setting), self.blocks.correct, fitting, scored,
                                            setting["width"], setting["alpha"], self.seed)
        self.converged.append(converged)
        return forecasts
