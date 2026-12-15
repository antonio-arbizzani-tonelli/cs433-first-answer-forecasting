"""Bayesian knowledge tracing (protocol section 7).

Four parameters per skill: initial knowledge, learning, guess and slip (no forgetting), fitted by
maximum likelihood on the fitting rows, with guess and slip below one half. The skill is the same
for all rows, the lesson (rows without a lesson form one skill) or the exercise format. A skill
absent from the fitting rows takes the parameters fitted with one skill for all.

The knowledge before a row is filtered from the learner's history rows of the same skill. Fitting
and scored rows belong to different learners, so a scored learner starts at the initial knowledge."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from analysis_settings import BKT_START, BKT_UPPER_BOUNDS, PROBABILITY_CLIP
from forecasting.data.dataset import history_rows

STARTING_PARAMETERS = np.array(BKT_START)
UPPER_BOUNDS = np.array(BKT_UPPER_BOUNDS)


def parameters_from(logits):
    return UPPER_BOUNDS * expit(logits)


def logits_from(parameters):
    share = parameters / UPPER_BOUNDS
    return np.log(share / (1 - share))


def filtered_forecasts(learner_positions, same_skill_history, correct, parameters):
    """P(full credit) of every row of one skill, given its learner's earlier rows of that skill.

    learner_positions: for each learner, the positions of its rows of this skill, in submission order;
    same_skill_history: for every row, how many of these rows its history holds."""
    initial, learning, guess, slip = parameters
    forecasts = np.empty(len(correct))
    for positions in learner_positions:
        knowledge = [initial]  # knowledge[k]: after the learner's first k rows of this skill
        for earlier in positions[:-1]:
            before = knowledge[-1]
            if correct[earlier]:
                posterior = before * (1 - slip) / (before * (1 - slip) + (1 - before) * guess)
            else:
                posterior = before * slip / (before * slip + (1 - before) * (1 - guess))
            knowledge.append(posterior + (1 - posterior) * learning)
        for row in positions:
            known = knowledge[same_skill_history[row]]
            forecasts[row] = known * (1 - slip) + (1 - known) * guess
    return forecasts


class KnowledgeTracing:
    """BKT on all rows of a table; forecast(split, setting) with setting {"skill": ...}."""

    def __init__(self, rows):
        self.rows = rows
        self.correct = rows["correct"].to_numpy(dtype=float)
        self.learners = rows["learner_id"].to_numpy()
        self.history = history_rows(rows)
        self.skills = {"all": np.zeros(len(rows), dtype=int),
                       "lesson": rows["lesson"].factorize()[0],
                       "format": rows["exercise_format"].factorize()[0]}
        self.same_skill_history = {
            name: np.array([(codes[past] == codes[i]).sum() for i, past in enumerate(self.history)])
            for name, codes in self.skills.items()}

    def learner_positions(self, positions):
        """The given positions grouped by learner, each group in submission order."""
        groups = {}
        for position in positions:
            groups.setdefault(self.learners[position], []).append(position)
        return list(groups.values())

    def fit(self, skill, positions):
        """Maximum-likelihood parameters of one skill from the fitting rows at these positions."""
        grouped = self.learner_positions(positions)
        same_skill_history = self.same_skill_history[skill]

        def loss(logits):
            p = filtered_forecasts(grouped, same_skill_history, self.correct, parameters_from(logits))[positions]
            p = np.clip(p, PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
            return -np.mean(self.correct[positions] * np.log(p) + (1 - self.correct[positions]) * np.log(1 - p))

        return parameters_from(minimize(loss, logits_from(STARTING_PARAMETERS), method="L-BFGS-B").x)

    def forecast(self, split, setting):
        _, fitting, scored = split
        codes = self.skills[setting["skill"]]
        one_skill_for_all = None
        forecasts = np.empty(len(self.rows))
        for code in np.unique(codes[scored]):
            fitting_rows = np.flatnonzero(fitting & (codes == code))
            if len(fitting_rows):
                parameters = self.fit(setting["skill"], fitting_rows)
            else:
                if one_skill_for_all is None:
                    one_skill_for_all = self.fit("all", np.flatnonzero(fitting))
                parameters = one_skill_for_all
            scored_rows = np.flatnonzero(scored & (codes == code))
            forecasts[scored_rows] = filtered_forecasts(self.learner_positions(scored_rows), self.same_skill_history[
                setting["skill"]], self.correct, parameters)[scored_rows]
        return forecasts[scored]
