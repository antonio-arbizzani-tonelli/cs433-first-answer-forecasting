"""Rasch, AFM and PFA (protocol section 7): L2 logistic regressions on the answer sequence.

- Rasch: learner ability + exercise difficulty (identical wording, exercise_id); an exercise absent
  from the fitting rows has difficulty 0.
- AFM: learner ability + for each exercise format an easiness and a learning rate per earlier
  answer of that format.
- PFA: for each format an easiness and a weight for each earlier success and failure of that format.
The skill is the exercise format. The intercept is not penalized. Rasch and AFM estimate a held-out
learner's ability from the history (held_out_learners.py); PFA reads the history directly."""

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from analysis_settings import MAX_ITERATIONS
from forecasting.data.dataset import history_rows
from forecasting.models.held_out_learners import held_out_forecasts


def same_format_counts(rows, history):
    """For every row: earlier answers and earlier successes of the same format."""
    formats, correct = rows["exercise_format"].to_numpy(), rows["correct"].to_numpy(dtype=float)
    answers, successes = np.zeros(len(rows)), np.zeros(len(rows))
    for i, past in enumerate(history):
        same = past[formats[past] == formats[i]]
        answers[i], successes[i] = len(same), correct[same].sum()
    return answers, successes


class AnswerSequenceRegression:
    """One of Rasch, AFM, PFA on all rows of a table; forecast(split, setting) with setting {"C": ...}."""

    def __init__(self, rows, kind):
        self.kind, self.rows = kind, rows
        self.correct = rows["correct"].to_numpy(dtype=float)
        self.history = history_rows(rows)
        formats = OneHotEncoder(sparse_output=False).fit_transform(rows[["exercise_format"]])
        answers, successes = same_format_counts(rows, self.history)
        self.skill_columns = {
            "rasch": None,
            "afm": np.hstack([formats, formats * answers[:, None]]),
            "pfa": np.hstack([formats, formats * successes[:, None], formats * (answers - successes)[:, None]]),
        }[kind]

    def item_inputs(self, fitting):
        """Every input that is not the learner's ability, for all rows."""
        if self.kind == "rasch":
            encoder = OneHotEncoder(handle_unknown="ignore").fit(self.rows.loc[fitting, ["exercise_id"]])
            return encoder.transform(self.rows[["exercise_id"]]).tocsr()
        return sparse.csr_matrix(self.skill_columns)

    def forecast(self, split, setting):
        _, fitting, scored = split
        items = self.item_inputs(fitting)
        if self.kind == "pfa":
            inputs = items[fitting]
        else:
            learners = OneHotEncoder().fit_transform(self.rows.loc[fitting, ["learner_id"]])
            inputs = sparse.hstack([learners, items[fitting]]).tocsr()  # learner columns first, item columns last
        model = LogisticRegression(C=setting["C"], max_iter=MAX_ITERATIONS["rasch_afm_pfa"])
        model.fit(inputs, self.correct[fitting].astype(int))
        item_weights = model.coef_[0][inputs.shape[1] - items.shape[1]:]
        offsets = model.intercept_[0] + items @ item_weights
        if self.kind == "pfa":
            return 1 / (1 + np.exp(-offsets[scored]))
        ability = np.ones((len(self.rows), 1))  # a held-out learner has one ability, with weight 1 on every row
        return held_out_forecasts(self.history, np.flatnonzero(scored), offsets, ability, self.correct,
                                  1 / setting["C"])
