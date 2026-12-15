"""The comparisons of the report study (docs/REPORT_STUDY_PROTOCOL.md, sections 6 to 9), shared by its
steps on development and on the test.

Every function takes forecasts with the columns split, activity_id, correct, learner_id, new_wording and
one column per model."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_settings import (ACTIVITY_COUNT_LABELS, BOOTSTRAP_DRAWS, HISTORY_BINS, HISTORY_LABELS, MAIN_MODELS,
                               SEED)
from forecasting.data.learner_groups import activity_bins
from forecasting.evaluation.reporting import (LOWER_COLOR, compare, difference, difference_color, difference_legend,
                                              difference_with_interval, draw_difference, new_wording_log_losses,
                                              p_value_text)
from forecasting.evaluation.scores import answer_log_loss, calibration_error, holm, paired_p_value
from forecasting.features.structure import exercise_kind
from forecasting.models.report_models import NAMES

PANELS_COMPARED = {"new_wording": "New wording", "all_activities": "All activities"}
# Each main model against the very basic baseline, then the three pairs of main models (section 6).
PRIMARY_PAIRS = [*((name, "very_basic_baselines") for name in MAIN_MODELS),
                 ("logistic", "dkt_three_seeds"), ("logistic", "language_model"), ("dkt_three_seeds", "language_model")]
GROUPS = {"history_group": "Earlier answers", "account_class": "Account class", "exercise_format": "Format",
          "language": "Language"}
# Group calibration adds learner activity in both studies (docs/PROTOCOL.md, section 11; report study protocol,
# section 9); the mitigations use GROUPS.
GROUPS_WITH_LEARNER_ACTIVITY = {**GROUPS, "learner_activity": "Learner activity"}


def primary_comparisons(forecasts, names, pairs=PRIMARY_PAIRS):
    """The pairs whose two models are in `names`, on new wording and on all activities, with
    two-sided p-values Holm-adjusted together."""
    result = {}
    for first, second in (pair for pair in pairs if set(pair) <= set(names)):
        item = compare(forecasts, first, second)
        for panel in PANELS_COMPARED:
            part = forecasts[forecasts["new_wording"]] if panel == "new_wording" else forecasts
            item[panel]["p_value"] = paired_p_value(part["correct"], part[first], part[second], part["learner_id"])
        result[f"{first} minus {second}"] = item
    keys = [(pair, panel) for pair in result for panel in PANELS_COMPARED]
    for (pair, panel), adjusted in zip(keys, holm([result[pair][panel]["p_value"] for pair, panel in keys])):
        result[pair][panel]["p_value_holm"] = adjusted
    return result


def with_descriptions(forecasts, rows, texts):
    """The forecasts with what describes each answer: the exercise format and kind, the language, the
    account class, the learner's number of earlier answers and its group, and the learner activity (the
    learner's number of graded first answers in `rows`, in the bins of the learner draw)."""
    kinds = {activity: exercise_kind(exercise_format, texts[activity])
             for activity, exercise_format in zip(rows["activity_id"], rows["exercise_format"])}
    answers_per_learner = rows.groupby("learner_id").size()
    activity = rows["learner_id"].map(activity_bins(answers_per_learner).astype(str))
    described = rows[["activity_id", "earlier_answers", "account_class", "exercise_format", "language"]].assign(
        exercise_kind=rows["activity_id"].map(kinds),
        history_group=pd.cut(rows["earlier_answers"].to_numpy(), HISTORY_BINS, labels=HISTORY_LABELS),
        learner_activity=pd.Categorical(activity, categories=ACTIVITY_COUNT_LABELS))
    return forecasts.merge(described, on="activity_id", validate="many_to_one")


def gain_by_group(forecasts, names, column, reference="very_basic_baselines"):
    """On new wording, in each group of `column`: the answers, the reference's log loss and each
    model's paired difference from it."""
    new = forecasts[forecasts["new_wording"]]
    return {str(group): {"answers": len(part),
                         "reference_log_loss": new_wording_log_losses(part, [reference])[reference],
                         "differences": {name: difference(part, name, reference)
                                         for name in names if name != reference}}
            for group, part in new.groupby(column, observed=True)}


def calibration_gap(part, name):
    """Mean forecast minus share with full credit, with a 95% interval from resampling learners."""
    gap = part[name].to_numpy() - part["correct"].to_numpy(dtype=float)
    codes = np.unique(part["learner_id"], return_inverse=True)[1]
    sums, counts = np.bincount(codes, weights=gap), np.bincount(codes)
    draws = np.random.default_rng(SEED).integers(0, len(sums), size=(BOOTSTRAP_DRAWS, len(sums)))
    low, high = np.percentile(sums[draws].sum(axis=1) / counts[draws].sum(axis=1), [2.5, 97.5])
    return {"difference": float(gap.mean()), "interval_95": [float(low), float(high)]}


def group_calibration(forecasts, names, groups=GROUPS):
    """On all activities, for every grouping of `groups`: learners, answers, share with full credit and,
    per model, log loss, calibration error and mean forecast minus share (with an interval)."""
    return {column: {str(group): {"learners": int(part["learner_id"].nunique()), "answers": len(part),
                                  "share_correct": float(part["correct"].mean()),
                                  **{name: {"log_loss": float(answer_log_loss(part["correct"], part[name]).mean()),
                                            "calibration_error": float(calibration_error(
                                                part["correct"].to_numpy(dtype=float), part[name].to_numpy())),
                                            "mean_forecast_minus_share": calibration_gap(part, name)}
                                     for name in names}}
                     for group, part in forecasts.groupby(column, observed=True)}
            for column in groups}


def group_calibration_tables(calibration, names, groups, labels):
    """The Markdown tables of `group_calibration`: one per grouping, with each model's log loss and
    calibration gap."""
    lines = []
    for column, title in groups.items():
        lines += ["", f"**By {title.lower()}, all activities** (log loss; calibration: mean forecast minus share "
                  "with full credit, 95% interval; above 0: forecasts too high, below 0: too low)", "",
                  f"| {title} | Learners | Answers | Share | "
                  + " | ".join(f"Log loss, {labels[name]} | Calibration, {labels[name]}" for name in names) + " |",
                  "| --- | ---: | ---: | ---: |" + " ---: | ---: |" * len(names)]
        lines += [f"| {group.replace('_', ' ') or 'missing'} | {item['learners']} | {item['answers']:,} "
                  f"| {item['share_correct']:.2f} | "
                  + " | ".join(f"{item[name]['log_loss']:.3f} | "
                               f"{difference_with_interval(item[name]['mean_forecast_minus_share'])}" for name in names)
                  + " |" for group, item in calibration[column].items()]
    return lines


def draw_primary_comparisons(summary, target, learners, names=NAMES):
    """The primary comparisons on both panels, with 95% intervals and Holm-adjusted p-values;
    `learners` names the learners scored, for the title; `names` labels the models."""
    pairs = list(summary["primary_comparisons"])
    labels = [" − ".join(names[name] for name in pair.split(" minus ")) for pair in pairs]
    height = 0.45 * len(pairs) + 1.8
    fig, axes = plt.subplots(1, 2, figsize=(12, height), sharey=True)
    for ax, (panel, title) in zip(axes, PANELS_COMPARED.items()):
        for i, pair in enumerate(pairs):
            item = summary["primary_comparisons"][pair][panel]
            draw_difference(ax, i, item, difference_color(item), capsize=3, markersize=6)
            ax.annotate(f"p: {p_value_text(item['p_value_holm'])}", (item["interval_95"][1], i), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8)
        left, right = ax.get_xlim()
        ax.axvspan(left, 0, color=LOWER_COLOR, alpha=0.06)
        ax.set_xlim(left, right + (right - left) * 0.25)
        ax.axvline(0, color="black", linewidth=1)
        ax.set_yticks(range(len(pairs)), labels, fontsize=9)
        ax.set_ylim(len(pairs) - 0.5, -0.5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("← the first is better      log loss, first minus second      the second is better →",
                      fontsize=8)
    difference_legend(fig, "first lower", "first higher")
    fig.suptitle(f"Primary comparisons on {learners} (95% intervals; p: Holm-adjusted)", fontsize=11)
    fig.tight_layout(rect=(0, 0.6 / height, 1, 1))
    fig.savefig(target, dpi=150)
    plt.close(fig)
