"""L2 logistic regression on an input set of the blocks H, S, T, R, L (protocol section 7), from scikit-learn."""

import numpy as np
from sklearn.linear_model import LogisticRegression

from analysis_settings import MAX_ITERATIONS


def fitted_logistic(inputs, correct, fitting, C):
    """The L2 logistic regression fitted on the fitting rows."""
    model = LogisticRegression(C=C, max_iter=MAX_ITERATIONS["logistic"])
    return model.fit(inputs[fitting], np.asarray(correct)[fitting].astype(int))


def logistic_forecast(inputs, correct, fitting, scored, C):
    """Fit on the fitting rows, return the probability of full credit of the scored rows."""
    return fitted_logistic(inputs, correct, fitting, C).predict_proba(inputs[scored])[:, 1]


class LogisticFamily:
    """forecast(split, setting): the setting is the input set, the text and neighbour settings, and C."""

    def __init__(self, blocks):
        self.blocks = blocks
        self.fitted_model = None  # the model of the last fit (step 8 saves it)

    def forecast(self, split, setting):
        _, fitting, scored = split
        inputs = self.blocks.inputs(split, setting)
        self.fitted_model = fitted_logistic(inputs, self.blocks.correct, fitting, setting["C"])
        return self.fitted_model.predict_proba(inputs[scored])[:, 1]
