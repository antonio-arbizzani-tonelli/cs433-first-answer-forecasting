"""Diagnostics on development shared by both studies: learning curves, calibration, errors by group,
the mitigations of protocol section 11, and their figures.

Forecast tables have the columns split, activity_id, correct, learner_id, new_wording, the
descriptions of report_comparisons.with_descriptions and one column per model."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from analysis_settings import (ALL_ACTIVITIES_TOLERANCE, CALIBRATION_BINS, CONFIDENT_ERRORS_SHOWN, FAMILY_MARGIN,
                               FORECAST_DISTANCE,
                               LEARNING_CURVE_SEEDS, LEARNING_CURVE_SHARES, PLATT_SCALING_C, PROBABILITY_CLIP, SEED)
from forecasting.data import dataset
from forecasting.data.splits import FOLDS, inner_names, inner_splits, outer_name, outer_split
from forecasting.evaluation.choice_rule import apply_rule
from forecasting.evaluation.report_comparisons import group_calibration
from forecasting.evaluation.reporting import compare, difference_with_interval
from forecasting.evaluation.scores import answer_log_loss
from forecasting.models.logistic_regression import logistic_forecast


def learning_curves(refit, rows):
    """For each share of the fitting learners (drawn with each seed of LEARNING_CURVE_SEEDS when below
    1): the log loss on the drawn fitting rows and on the outer fold, new wording and all, mean of the
    folds and draws. refit(fold, split) returns the forecasts of the split's scored rows by the model
    of that outer fold."""
    result = {}
    for share in LEARNING_CURVE_SHARES:
        points = []
        for draw_seed in LEARNING_CURVE_SEEDS if share < 1 else [SEED]:
            for fold in FOLDS:
                split_name, fitting, scored = outer_split(rows, fold)
                learners = np.unique(rows.loc[fitting, "learner_id"])
                drawn = np.random.default_rng(draw_seed).choice(learners, round(share * len(learners)), replace=False)
                subset = fitting & rows["learner_id"].isin(drawn).to_numpy()
                label = f"{split_name}_share_{share}_draw_{draw_seed}"
                own = refit(fold, (f"{label}_own", subset, subset))
                forecast = refit(fold, (label, subset, scored))
                new = dataset.new_wording_rows(split_name, rows["activity_id"])[scored]
                losses = answer_log_loss(rows.loc[scored, "correct"], forecast)
                points.append([answer_log_loss(rows.loc[subset, "correct"], own).mean(), losses[new].mean(),
                               losses.mean()])
        fitting_loss, new_loss, all_loss = np.mean(points, axis=0)
        result[str(share)] = {"fitting_rows": float(fitting_loss), "new_wording": float(new_loss),
                              "all_activities": float(all_loss), "fits": len(points)}
    return result


def reliability(part, name):
    """Ten equal-width bins of the forecast: answers, mean forecast and share with full credit."""
    bins = np.minimum((part[name].to_numpy() * CALIBRATION_BINS).astype(int), CALIBRATION_BINS - 1)
    grouped = pd.DataFrame({"bin": bins, "forecast": part[name].to_numpy(), "correct": part["correct"].to_numpy()})
    return [{"bin": int(b), "answers": len(g), "mean_forecast": float(g["forecast"].mean()),
             "share_correct": float(g["correct"].mean())} for b, g in grouped.groupby("bin")]


def errors_by_group(forecasts, names, column):
    """The log loss of every model in each group of `column`, on the answers given (the steps pass the
    new-wording answers)."""
    return {str(group): {"answers": len(part), **{name: float(answer_log_loss(part["correct"], part[name]).mean())
                                                   for name in names}}
            for group, part in forecasts.groupby(column, observed=True)}


def confident_errors(new, name):
    """The new-wording answers with the highest log loss: what was shown, the forecast and the outcome."""
    part = new.assign(loss=answer_log_loss(new["correct"], new[name])).nlargest(CONFIDENT_ERRORS_SHOWN, "loss")
    return [{"format": row.exercise_format, "kind": row.exercise_kind, "earlier_answers": int(row.earlier_answers),
             "forecast": float(getattr(row, name)), "full_credit": int(row.correct)} for row in part.itertuples()]


def shuffled_texts(rows, texts):
    """Every exercise's texts replaced by those of another exercise, by one permutation of the exercises."""
    exercises = np.sort(rows["exercise_id"].unique())
    first_activity = rows.drop_duplicates("exercise_id").set_index("exercise_id")["activity_id"]
    swapped = dict(zip(exercises, np.random.default_rng(SEED).permutation(exercises)))
    return {activity: texts[first_activity[swapped[exercise]]]
            for activity, exercise in zip(rows["activity_id"], rows["exercise_id"])}


def distance_from_format_rate(new, names, reference="very_basic_baselines"):
    """How far each model's forecasts move from the format rate's on new wording: the share of answers
    whose forecast differs from it by more than FORECAST_DISTANCE, and the 10th and 90th percentiles of
    the forecasts."""
    return {name: {"share_beyond_distance": float(((new[name] - new[reference]).abs() > FORECAST_DISTANCE).mean()),
                   "percentiles_10_90": [float(new[name].quantile(share)) for share in (0.1, 0.9)]}
            for name in [reference, *names]}


# --- Mitigations of protocol section 11 -----------------------------------------------------------

def platt_by_group(fitting, scored, name, column):
    """Platt scaling per group: in each group, a logistic fit of the outcome on the forecast's logit
    (penalty C = PLATT_SCALING_C), fitted on `fitting` and applied to `scored`; a group absent from
    `fitting` keeps its forecast."""
    result = scored[name].to_numpy().copy()
    for group, part in scored.groupby(column, observed=True):
        train = fitting[fitting[column] == group]
        if train["correct"].nunique() < 2:
            continue
        model = LogisticRegression(C=PLATT_SCALING_C).fit(
            logit(np.clip(train[[name]], PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)), train["correct"].astype(int))
        inputs = logit(np.clip(part[[name]], PROBABILITY_CLIP, 1 - PROBABILITY_CLIP))
        result[scored.index.get_indexer(part.index)] = model.predict_proba(inputs)[:, 1]
    return result


def recalibrated(forecasts, name, column):
    """The model recalibrated by group: in each outer fold, each inner split by the other three inner
    splits' forecasts, and the outer split by the four."""
    result = pd.Series(np.nan, index=forecasts.index)
    for fold in FOLDS:
        inner = inner_names(fold)
        for split in [*inner, outer_name(fold)]:
            fitting = forecasts[forecasts["split"].isin([other for other in inner if other != split])]
            scored = forecasts[forecasts["split"] == split]
            result[scored.index] = platt_by_group(fitting, scored, name, column)
    return result.to_numpy()


def with_added_inputs(rows, blocks, settings, added):
    """Logistic regression at `settings` ({outer fold: setting}), with the inputs added(split, setting)
    appended to its own, on the inner and outer splits of every fold: a table of split, activity_id,
    variant."""
    parts = []
    for fold, setting in settings.items():
        for split in [*inner_splits(rows, fold), outer_split(rows, fold)]:
            name, fitting, scored = split
            inputs = np.hstack([blocks.inputs(split, setting), added(split, setting)])
            parts.append(pd.DataFrame({"split": name, "activity_id": rows.loc[scored, "activity_id"].to_numpy(),
                                       "variant": logistic_forecast(inputs, blocks.correct, fitting, scored,
                                                                    setting["C"])}))
    return pd.concat(parts, ignore_index=True)


def with_first_answer_indicators(rows, blocks, settings):
    """with_added_inputs with indicators of 0, 1 and 2 earlier answers (their coefficients are the
    fitted offsets)."""
    indicators = np.column_stack([(rows["earlier_answers"] == count).to_numpy(dtype=float) for count in (0, 1, 2)])
    return with_added_inputs(rows, blocks, settings, lambda split, setting: indicators)


def with_format_history_interactions(rows, blocks, settings):
    """with_added_inputs with the product of each history summary (block H, standardized on the split's
    fitting rows) and the indicator of each exercise format."""
    formats = pd.get_dummies(rows["exercise_format"]).to_numpy(dtype=float)

    def interactions(split, setting):
        history = blocks.block("H", split, setting)
        return (history[:, :, None] * formats[:, None, :]).reshape(len(rows), -1)
    return with_added_inputs(rows, blocks, settings, interactions)


def judged_by_the_rule(forecasts, name, groups):
    """The variant against the model: the rule's decision in each outer fold on its inner forecasts,
    the paired difference on the outer folds, and the group calibration of the variant there."""
    decisions = {outer_name(fold): apply_rule(forecasts[forecasts["split"].isin(inner_names(fold))],
                                              [name, "variant"])[0] == "variant" for fold in FOLDS}
    outer = forecasts[forecasts["split"].isin([outer_name(fold) for fold in FOLDS])]
    return {"replaces_in_outer_folds": decisions, "variant_minus_model": compare(outer, "variant", name),
            "group_calibration_after": group_calibration(outer.assign(**{name: outer["variant"]}), [name], groups)}


def mitigations(forecasts, name, groups, indicators=None):
    """Every mitigation of section 11 for the model `name`, judged by the rule: the recalibration by
    learner history and by account class, and, when given, the variant with first-answer indicators
    (a table of split, activity_id, variant)."""
    result = {f"recalibration_by_{column}": judged_by_the_rule(
        forecasts.assign(variant=recalibrated(forecasts, name, column)), name, groups)
        for column in ("history_group", "account_class")}
    if indicators is not None:
        result["indicators_of_0_1_2_earlier_answers"] = judged_by_the_rule(
            forecasts.merge(indicators, on=["split", "activity_id"], validate="one_to_one"), name, groups)
    return result


def mitigation_table(mitigations_found, name, labels, title="Mitigations for {model}** (protocol section 11"):
    """The Markdown table of `mitigations`, or of any variants judged by the rule."""
    lines = ["", f"**{title.format(model=labels[name])}; variant minus model on the 5 outer "
             f"folds, above 0: the variant is worse; replaces: in how many outer folds the rule, with margin "
             f"{FAMILY_MARGIN} and tolerance {ALL_ACTIVITIES_TOLERANCE}, takes the variant on the inner forecasts)",
             "", "| Variant | New wording | All activities | Replaces |", "| --- | ---: | ---: | ---: |"]
    for mitigation, item in mitigations_found.items():
        versus = item["variant_minus_model"]
        lines.append(f"| {mitigation.replace('_', ' ')} | {difference_with_interval(versus['new_wording'])} "
                     f"| {difference_with_interval(versus['all_activities'])} "
                     f"| {sum(item['replaces_in_outer_folds'].values())} of {len(item['replaces_in_outer_folds'])} |")
    return lines


def draw_learning_curves(curves, target, labels):
    """Log loss on the own fitting rows and on the outer fold, by share of the fitting learners;
    curves: {model: learning_curves(...)}, labels: {model: its name in the figure}."""
    fig, axes = plt.subplots(1, len(curves), figsize=(4.5 * len(curves), 3.6), squeeze=False)
    for ax, (name, curve) in zip(axes.flat, curves.items()):
        shares = [float(share) for share in curve]
        for key, label in (("fitting_rows", "own fitting rows"), ("all_activities", "outer, all"),
                           ("new_wording", "outer, new wording")):
            ax.plot(shares, [item[key] for item in curve.values()], marker="o", label=label)
        ax.set_title(labels[name], fontsize=10)
        ax.set_xlabel("Share of the fitting learners", fontsize=9)
        ax.set_ylabel("Log loss", fontsize=9)
        ax.legend(fontsize=8)
    fig.suptitle("Learning curves (gap between the lines: overfitting; both high: underfitting)", fontsize=11)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)


def draw_group_calibration(calibration, names, groups, target, labels):
    """For each grouping of `groups` ({column: title}), each model's mean forecast minus share with full
    credit, with 95% intervals; calibration: report_comparisons.group_calibration(...)."""
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 3.8))
    for ax, (column, title) in zip(axes, groups.items()):
        items = calibration[column]
        for offset, name in enumerate(names):
            for i, item in enumerate(items.values()):
                gap = item[name]["mean_forecast_minus_share"]
                low, high = gap["interval_95"]
                ax.errorbar(gap["difference"], i + 0.2 * (offset - (len(names) - 1) / 2),
                            xerr=[[gap["difference"] - low], [high - gap["difference"]]],
                            fmt="o", color=f"C{offset}", markersize=4, capsize=2,
                            label=labels[name] if i == 0 else None)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(range(len(items)), [f"{group.replace('_', ' ') or 'missing'} ({item['answers']:,})"
                                          for group, item in items.items()], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Mean forecast minus share (above 0: too high)", fontsize=8)
    axes[0].legend(fontsize=7)
    fig.suptitle("Calibration by group, all activities (0: calibrated in the group; answers in brackets)", fontsize=11)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)
