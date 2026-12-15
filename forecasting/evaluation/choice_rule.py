"""The choice rule of protocol section 8, shared by both studies."""

from analysis_settings import ALL_ACTIVITIES_TOLERANCE, FAMILY_MARGIN
from forecasting.evaluation.scores import answer_log_loss, paired_difference


def apply_rule(forecasts, names, margin=FAMILY_MARGIN, tolerance=ALL_ACTIVITIES_TOLERANCE, loss=answer_log_loss):
    """From the first model, each next one replaces the current choice if it is lower on new wording by
    at least `margin` with a 95% interval below zero, and not higher on all activities by more than
    `tolerance`; `loss` scores each answer (the log loss; the Brier score in a check of section 10).
    Returns the choice and every step."""
    current, steps = names[0], []
    new = forecasts[forecasts["new_wording"]]
    for name in names[1:]:
        on_new = paired_difference(new["correct"], new[name], new[current], new["learner_id"], loss)
        on_all = paired_difference(forecasts["correct"], forecasts[name], forecasts[current],
                                   forecasts["learner_id"], loss)
        replaces = (on_new["difference"] <= -margin and on_new["interval_95"][1] < 0
                    and on_all["difference"] <= tolerance)
        steps.append({"model": name, "current_choice": current, "new_wording": on_new, "all_activities": on_all,
                      "replaces": bool(replaces)})
        current = name if replaces else current
    return current, steps
