"""The panels of protocol section 3, paired comparisons on them, and the number formats of the result files."""

from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from analysis_settings import BOOTSTRAP_DRAWS, SEED
from forecasting.evaluation.scores import answer_log_loss, paired_difference, scores

PANELS = {"new_wording": "New wording", "near_matches": "Near matches", "all_activities": "All activities"}


def panels(forecasts):
    """The scored rows of each panel (needs the new_wording column)."""
    return {"new_wording": forecasts[forecasts["new_wording"]], "near_matches": forecasts[~forecasts["new_wording"]],
            "all_activities": forecasts}


def difference(part, first, second):
    """Paired difference in log loss on these answers, and the number of folds where `first` is lower."""
    item = paired_difference(part["correct"], part[first], part[second], part["learner_id"])
    loss = answer_log_loss(part["correct"], part[first]) - answer_log_loss(part["correct"], part[second])
    item["folds_lower_than_compared"] = int((pd.Series(loss).groupby(part["split"].to_numpy()).mean() < 0).sum())
    item["answers"] = len(part)
    return item


def compare(forecasts, first, second):
    """The paired difference on every panel."""
    return {"compared_with": second, **{panel: difference(part, first, second)
                                         for panel, part in panels(forecasts).items()}}


def new_wording_log_losses(forecasts, names):
    """{name: mean log loss on the new-wording rows} for these forecast columns."""
    new = forecasts[forecasts["new_wording"]]
    return {name: float(answer_log_loss(new["correct"], new[name]).mean()) for name in names}


LOWER_COLOR = "#2E7D32"  # the interval is below 0: lower log loss
HIGHER_COLOR = "#C62828"  # the interval is above 0: higher log loss
NOT_DISTINGUISHABLE_COLOR = "#9E9E9E"  # the interval includes 0


def difference_color(item):
    """The colour of a paired difference in the figures that read at a glance."""
    low, high = item["interval_95"]
    return LOWER_COLOR if high < 0 else HIGHER_COLOR if low > 0 else NOT_DISTINGUISHABLE_COLOR


def difference_legend(fig, lower, higher, others=()):
    """A legend under the figure: the meaning of each colour, then any (colour, label) of `others`."""
    entries = [*others, (LOWER_COLOR, lower), (HIGHER_COLOR, higher),
               (NOT_DISTINGUISHABLE_COLOR, "not distinguishable")]
    fig.legend(handles=[Line2D([], [], marker="o", color=color, linestyle="", label=label)
                        for color, label in entries], loc="lower center", ncol=len(entries), fontsize=8, frameon=False)


def draw_difference(ax, position, item, color=None, capsize=2, markersize=4):
    """One paired difference with its 95% interval at height `position`; by default dark when the
    interval excludes 0, grey when it includes it."""
    value, (low, high) = item["difference"], item["interval_95"]
    color = color or ("#8C8C8C" if low <= 0 <= high else "#222222")
    ax.errorbar(value, position, xerr=[[value - low], [high - value]], fmt="o", color=color, capsize=capsize,
                markersize=markersize)


def full_credit_intervals(rows, column):
    """95% interval of the full-credit share for every value of a column, resampling whole learners
    (a learner's answers are not independent, so resampling answers would give too narrow intervals)."""
    successes = rows.pivot_table(index="learner_id", columns=column, values="correct", aggfunc="sum",
                                 fill_value=0, observed=False)
    answers = rows.pivot_table(index="learner_id", columns=column, values="correct", aggfunc="size",
                               fill_value=0, observed=False)
    draws = np.random.default_rng(SEED).integers(0, len(successes), size=(BOOTSTRAP_DRAWS, len(successes)))
    # A rare value can be missing from a resample (0 answers): that draw gives no share for it.
    with np.errstate(invalid="ignore"):
        shares = (successes.to_numpy(dtype=float)[draws].sum(axis=1)
                  / answers.to_numpy(dtype=float)[draws].sum(axis=1))
    low, high = np.nanpercentile(shares, [2.5, 97.5], axis=0)
    return {str(key): [round(float(a), 3), round(float(b), 3)] for key, a, b in zip(successes.columns, low, high)}


def score_all(forecasts, names):
    """{model: {panel: its scores}} for each named forecast column, on every panel (new wording, near
    matches, all activities)."""
    return {name: {panel: scores(part["correct"], part[name], part["learner_id"], part["split"])
                   for panel, part in panels(forecasts).items()} for name in names}


def three_decimals(value):
    """Three decimals, with a true minus sign and no negative zero."""
    return f"{round(value, 3) + 0.0:.3f}".replace("-", "−")


def p_value_text(p_value):
    """Three decimals, or "< 0.01" below 0.01. The tests are read at 0.05, and a bootstrap p-value is
    resolved only to about the Holm factor (up to the number of comparisons) over the number of draws,
    so the digits below 0.01 would carry no information."""
    return "< 0.01" if p_value < 0.01 else f"{p_value:.3f}"


def auc_text(value):
    """Three decimals, or "undefined" when every answer has the same outcome."""
    return "undefined" if value is None else f"{value:.3f}"


def difference_with_interval(item):
    """A paired difference and its 95% interval, as in the tables."""
    low, high = item["interval_95"]
    return f"{three_decimals(item['difference'])} ({three_decimals(low)}, {three_decimals(high)})"


def rounded(value):
    """Every float of a nested result rounded to 5 decimals, for the JSON files."""
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return value
