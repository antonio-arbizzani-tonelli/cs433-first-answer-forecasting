"""Step 5: tune every model family of protocol section 7 on the 25 development splits.

In each outer fold, a family chooses its setting on the outer fold's 4 inner splits (lowest log loss
on new wording, ties to the simpler setting, the grid widened at a chosen edge), then the chosen
setting is fitted on the outer fold's fitting rows and forecasts its scored rows. The logistic
family runs first: the trees, MLP, matrix factorization, hierarchical and sequence families take
its text (and neighbour) settings of the same outer fold. The language models run on a GPU of the Kuma
cluster (other_studies/complete_study/language_models/); their forecasts are read when they are back. The average of two
comes last, from the families completed.

Usage: python other_studies/complete_study/step_05_tune_model_families.py [family ...]
With names, only these families are tuned (several runs can go in parallel once the logistic is
done). Without names, every family whose forecasts are missing is tuned, in the order of section 8,
and the summary is rebuilt from all completed families.

Writes, for each family, its forecasts (inner splits of the chosen setting and outer split) to
data/forecasts/other_studies/complete_study/step_05_tune_model_families/<family>.csv.gz and its search to
results/other_studies/complete_study/step_05_tune_model_families/search/<family>.json; then model_families.json (every number),
model_families_tables.md (the tables of other_studies/complete_study/RESULTS.md), model_families.png (each family against
the very basic baseline), tuning_curves.png (inner loss along one setting of each family) and
selection_optimism.png (outer minus inner loss against the number of settings evaluated)."""

import json
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis_settings import (FAMILY_ORDER, GRIDS, LANGUAGE_MODELS, MAX_GRID_WIDENINGS,  # noqa: E402
                               SEQUENCE_FAMILIES)
from forecasting import paths  # noqa: E402
from forecasting.data import dataset  # noqa: E402
from forecasting.data.splits import FOLDS, inner_names, inner_splits, outer_name, outer_split  # noqa: E402
from forecasting.evaluation.reporting import (LOWER_COLOR, PANELS, compare, difference,  # noqa: E402
                                              difference_color, difference_legend, difference_with_interval,
                                              draw_difference, new_wording_log_losses, rounded, score_all,
                                              three_decimals)
from forecasting.evaluation.scores import answer_log_loss  # noqa: E402
from forecasting.features.input_blocks import InputBlocks  # noqa: E402
from other_studies.complete_study.model_families import (AVERAGE_OF_TWO_WEIGHTS, FROM_LOGISTIC, NAMES, TUNED_HERE,  # noqa: E402
                                         average_of_logits, completed_families, lowest_two, make_family,
                                         merged_forecasts, read_search, setting_for_json, still_at_edges,
                                         tune_on_splits)
from forecasting.models.tuning import setting_key  # noqa: E402

OUTPUT = paths.COMPLETE_STUDY_RESULTS / "step_05_tune_model_families"
SEARCHES = OUTPUT / "search"
FORECASTS = paths.COMPLETE_STUDY_FORECASTS / "step_05_tune_model_families"
# Groups of new-wording answers by the number of the learner's earlier answers (step 3 uses the
# same groups, with 10 or more in one).
EARLIER_ANSWER_BINS = [-1, 0, 2, 9, 49, np.inf]
EARLIER_ANSWER_LABELS = ["0", "1-2", "3-9", "10-49", "50+"]


def tune_family(name, rows, blocks):
    """Tune in every outer fold; save the forecasts and the search."""
    family = make_family(name, rows, blocks)
    record, parts = {}, []
    for outer in FOLDS:
        splits = inner_splits(rows, outer)
        logistic_choice = (read_search(SEARCHES / "logistic.json")[outer_name(outer)]["chosen"]
                           if name in FROM_LOGISTIC else None)
        search, chosen, record[outer_name(outer)] = tune_on_splits(name, family, rows, splits, logistic_choice)
        outer_fold_split = outer_split(rows, outer)
        forecasts = {**search.forecasts[setting_key(chosen)],
                     outer_fold_split[0]: family.forecast(outer_fold_split, chosen)}
        for split, fitting, scored in [*splits, outer_fold_split]:
            parts.append(pd.DataFrame({"split": split, "activity_id": rows.loc[scored, "activity_id"].to_numpy(),
                                       "forecast": forecasts[split]}))
        print(f"{name} {outer_name(outer)}: {setting_for_json(chosen)}", flush=True)
    FORECASTS.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).to_csv(FORECASTS / f"{name}.csv.gz", index=False, compression=paths.REPEATABLE_GZIP)
    SEARCHES.mkdir(parents=True, exist_ok=True)
    (SEARCHES / f"{name}.json").write_text(json.dumps(rounded(record), indent=1) + "\n", encoding="utf-8")


def inner_losses(forecasts, names):
    """{outer fold: {family: log loss on the new-wording answers of the 4 inner splits pooled}}."""
    result = {}
    for outer in FOLDS:
        inner = forecasts[forecasts["split"].isin(inner_names(outer)) & forecasts["new_wording"]]
        result[outer_name(outer)] = {name: float(answer_log_loss(inner["correct"], inner[name]).mean())
                                     for name in names}
    return result


def pooled_inner_losses(forecasts, names):
    """{family: log loss on the new-wording answers of all 20 inner splits pooled}, aggregated like
    the outer score (every answer counts once per split that scores it)."""
    inner = forecasts[forecasts["split"].isin([name for fold in FOLDS for name in inner_names(fold)])]
    return new_wording_log_losses(inner, names)


def outer_losses_by_fold(outer, names):
    """{family: {outer fold: log loss on new wording}}."""
    return {name: {split: loss for split, loss in
                   ((split, new_wording_log_losses(part, [name])[name]) for split, part in outer.groupby("split"))}
            for name in names}


def by_earlier_answers(outer, names):
    """On new wording, in each group of earlier answers: the number of answers, the very basic
    baseline's log loss and every family's paired difference from it."""
    new = outer[outer["new_wording"]]
    groups = new.groupby(pd.cut(new["earlier_answers"], EARLIER_ANSWER_BINS, labels=EARLIER_ANSWER_LABELS),
                         observed=True)
    return {str(label): {"answers": len(part),
                         "very_basic_baseline_log_loss": new_wording_log_losses(part, ["very_basic_baselines"])[
                             "very_basic_baselines"],
                         "differences": {name: difference(part, name, "very_basic_baselines")
                                         for name in names if name != "very_basic_baselines"}}
            for label, part in groups}


def grids(searches):
    """For each family, its grid before widening and, in each outer fold where it was widened, the
    widened settings' final values (the settings taken from the logistic family are left out)."""
    result = {}
    for name, search in searches.items():
        first = {key: values for key, values in GRIDS.get(name, {}).items() if key not in FROM_LOGISTIC.get(name, ())}
        widened = {fold: {key: item["final_grid"][key] for key in item["widenings"]}
                   for fold, item in search.items() if item["widenings"]}
        result[name] = {"before_widening": {key: [setting_for_json({key: v})[key] for v in values]
                                            for key, values in first.items()},
                        "after_widening": widened}
    return result


def lowest_at_edges(searches, edges):
    """For the settings still at an edge: the values of the setting with the lowest inner loss of
    the search (the chosen setting can differ from it by a tie of SETTING_TIE_TOLERANCE)."""
    return {name: {fold: {key: searches[name][fold]["inner_losses"][0][0][key] for key in item}
                   for fold, item in folds.items()} for name, folds in edges.items()}


def add_average_of_two(forecasts, losses):
    """In each outer fold, the logit average of the two families with the lowest inner loss (ties:
    the simpler family); saved like the other families. Returns the pairs."""
    average, pairs = np.empty(len(forecasts)), {}
    for outer in FOLDS:
        pair = lowest_two(losses[outer_name(outer)])
        rows = forecasts["split"].isin([outer_name(outer), *inner_names(outer)]).to_numpy()
        average[rows] = average_of_logits([forecasts.loc[rows, name] for name in pair], AVERAGE_OF_TWO_WEIGHTS)
        pairs[outer_name(outer)] = pair
    forecasts["average_of_two"] = average
    forecasts[["split", "activity_id", "average_of_two"]].rename(columns={"average_of_two": "forecast"}).to_csv(
        FORECASTS / "average_of_two.csv.gz", index=False, compression=paths.REPEATABLE_GZIP)
    return pairs


# For the tuning curves: one setting per family that makes it more or less flexible, whether
# its grid is on a log scale, and whether larger values are more flexible (else the axis is reversed).
CURVE_SETTINGS = {"rasch": ("C", True, True), "afm": ("C", True, True), "pfa": ("C", True, True),
                  "logistic": ("C", True, True), "matrix_factorization": ("penalty", True, False),
                  "hierarchical": ("tau_ability", False, True), "boosted_trees": ("leaves", False, True),
                  "mlp": ("alpha", True, False),
                  **{family: ("epochs", False, True) for family in SEQUENCE_FAMILIES}}
CURVE_TOP = 0.03  # the curves are cut above this distance from the fold's lowest loss
SAME_POINT_GAP = 0.0003  # optimism figure: families this close, with as many settings, share one label
LABEL_GAP = 0.0008  # optimism figure: the smallest vertical distance between two labels in the column
CROWDED_FROM, LABEL_COLUMN = 100, 900  # optimism figure: from this many settings, labels go in a column here


SHORT_LABELS = {"input_set": "{}", "baseline": "{}", "skill": "{}", "text_encoder": "{}", "text_fields": "{}",
                "components_per_field": "{} components", "neighbours_k": "k {}", "neighbour_weight_power": "p {}",
                "exercise_features": "exercise features {}"}


def short_setting_text(name, setting):
    """A chosen setting in a few words, without the settings taken from the logistic."""
    if name == "average_of_two":
        return " + ".join(NAMES[family] for family in setting["families"])
    shared = FROM_LOGISTIC.get(name, ())
    words = [SHORT_LABELS.get(key, key + " {}").format("yes" if value is True else "no" if value is False else value)
             for key, value in setting.items() if key not in shared]
    return ", ".join(words).replace("_", " ")


def signed(value):
    """Three decimals with a sign, and 0.000 when the value rounds to zero."""
    text = three_decimals(value)
    return text if text == "0.000" or text.startswith("−") else "+" + text


def tables(summary):
    """The tables of other_studies/complete_study/RESULTS.md, from the unrounded numbers."""
    names = summary["families_completed"]
    lines = ["**Scores on the 5 outer folds** (inner: the log loss of the chosen settings on their inner splits, "
             "the answers of the 20 inner splits pooled; AUC: mean over the folds; difference: the family minus the "
             "very basic baseline chosen in each outer fold, paired by answer, with a 95% learner-bootstrap "
             "interval, below 0: the family is better; folds: in how many of "
             "the 5 outer folds the family is lower; settings: settings evaluated per outer fold, mean of the 5)", "",
             "| Family | Settings | Inner log loss, new wording | Log loss, new wording | Outer minus inner "
             "| Difference, new wording | Folds | Log loss, near matches | Log loss, all | Difference, all "
             "| AUC, new wording | Calibration error, new wording |",
             "| --- |" + " ---: |" * 11]
    for name in names:
        score = summary["outer_scores"][name]
        new, near, every = score["new_wording"], score["near_matches"], score["all_activities"]
        inner = summary["inner_log_loss_on_new_wording_pooled"][name]
        versus = summary["against_the_very_basic_baseline"].get(name)
        compared = (f"{difference_with_interval(versus['new_wording'])} "
                    f"| {versus['new_wording']['folds_lower_than_compared']} " if versus else "| ")
        settings = summary["settings_evaluated_per_fold"].get(name)
        lines.append(f"| {NAMES[name]} | {f'{settings:.0f}' if settings is not None else ''} | {inner:.3f} "
                     f"| {new['log_loss']:.3f} | {signed(new['log_loss'] - inner)} | {compared}"
                     f"| {near['log_loss']:.3f} | {every['log_loss']:.3f} "
                     f"| {difference_with_interval(versus['all_activities']) if versus else ''} "
                     f"| {new['auc']:.3f} | {new['calibration_error']:.3f} |")
    lines += ["", "**Other scores on the 5 outer folds** (AUC: mean over the folds; per-learner log loss: the mean "
              "of each learner's mean, so that every learner counts once)", "",
              "| Family | AUC, all | RMSE, new wording | RMSE, all | Accuracy, new wording | Accuracy, all "
              "| Calibration error, all | Per-learner log loss, new wording | Per-learner log loss, all |",
              "| --- |" + " ---: |" * 8]
    for name in names:
        new, every = summary["outer_scores"][name]["new_wording"], summary["outer_scores"][name]["all_activities"]
        lines.append(f"| {NAMES[name]} | {every['auc']:.3f} | {new['rmse']:.3f} | {every['rmse']:.3f} "
                     f"| {new['accuracy']:.3f} | {every['accuracy']:.3f} | {every['calibration_error']:.3f} "
                     f"| {new['per_learner_log_loss']:.3f} | {every['per_learner_log_loss']:.3f} |")
    lines += ["", "**Log loss on new wording in each outer fold**", "",
              "| Family | " + " | ".join(f"Fold {fold}" for fold in FOLDS) + " |", "| --- |" + " ---: |" * len(FOLDS)]
    for name in names:
        by_fold = summary["outer_log_loss_on_new_wording_by_fold"][name]
        lines.append(f"| {NAMES[name]} | " + " | ".join(f"{by_fold[outer_name(fold)]:.3f}" for fold in FOLDS) + " |")
    groups = summary["new_wording_by_earlier_answers"]
    lines += ["", "**Difference from the very basic baseline on new wording, by the learner's number of earlier "
              "answers** (paired by answer, with a 95% learner-bootstrap interval; first row: the baseline's log loss)",
              "", "| Family | " + " | ".join(f"{label.replace('-', '–')} earlier ({item['answers']:,} answers)"
                                         for label, item in groups.items()) + " |",
              "| --- |" + " ---: |" * len(groups),
              f"| {NAMES['very_basic_baselines']} | "
              + " | ".join(f"{item['very_basic_baseline_log_loss']:.3f}" for item in groups.values()) + " |"]
    for name in names:
        if name != "very_basic_baselines":
            lines.append(f"| {NAMES[name]} | "
                         + " | ".join(difference_with_interval(item["differences"][name]) for item in groups.values())
                         + " |")
    lines += ["", "**Settings chosen in each outer fold** (the text and neighbour settings that other families take "
              "from the logistic family are in its row only)", "",
              "| Family | " + " | ".join(f"Fold {fold}" for fold in FOLDS) + " |", "| --- |" + " --- |" * len(FOLDS)]
    for name in names:
        chosen = summary["chosen_settings"].get(name)  # none for the language models: one fixed recipe
        lines.append(f"| {NAMES[name]} | "
                     + " | ".join(short_setting_text(name, chosen[outer_name(fold)]) if chosen else "fixed recipe"
                                  for fold in FOLDS)
                     + " |")
    widened = [(name, fold, item) for name in names for fold, item in summary["widenings"].get(name, {}).items()]
    lines += ["", "**Grids widened at a chosen edge** (number of steps added, per setting; grid before widening and "
              "after)", ""]
    if widened:
        lines += ["| Family | Outer fold | Steps added | Before | After |", "| --- | --- | --- | --- | --- |"]
        for name, fold, item in widened:
            grid = summary["grids"][name]
            lines.append(f"| {NAMES[name]} | {fold.replace('_', ' ')} | "
                         + ", ".join(f"{key.replace('_', ' ')}: {steps}" for key, steps in item.items())
                         + " | " + "; ".join(f"{grid['before_widening'][key]}" for key in item)
                         + " | " + "; ".join(f"{grid['after_widening'][fold][key]}" for key in item) + " |")
    else:
        lines.append("None.")
    edges = [(name, fold, item) for name in names for fold, item in summary["still_at_an_edge"].get(name, {}).items()]
    lines += ["", "**Settings still at an edge of their final grid** (widening stopped at its limit of "
              f"{MAX_GRID_WIDENINGS} steps or at the lowest possible count)", ""]
    if edges:
        lines += ["| Family | Outer fold | Chosen | Lowest inner loss at |", "| --- | --- | --- | --- |"]
        lines += [f"| {NAMES[name]} | {fold.replace('_', ' ')} | "
                  + ", ".join(f"{key.replace('_', ' ')} {value}" for key, value in item.items()) + " | "
                  + ", ".join(f"{key.replace('_', ' ')} {value}"
                              for key, value in summary["lowest_loss_at_an_edge"][name][fold].items()) + " |"
                  for name, fold, item in edges]
    else:
        lines.append("None.")
    if summary["families_not_completed"]:
        lines += ["", "**Not completed:** " + ", ".join(NAMES[name] for name in summary["families_not_completed"])
                  + "."]
    return "\n".join(lines) + "\n"


def draw_family_scores(summary, target):
    """Each family minus the very basic baseline, in log loss, with 95% intervals, on the three
    panels, from the lowest log loss on new wording down; green: lower, red: higher, grey: not
    distinguishable."""
    compared = [name for name in summary["families_completed"] if name in summary["against_the_very_basic_baseline"]]
    names = sorted(compared, key=lambda name: summary["outer_scores"][name]["new_wording"]["log_loss"])
    height = 0.32 * len(names) + 2.2  # inches
    fig, axes = plt.subplots(1, 3, figsize=(14, height), sharey=True)
    for ax, (panel, title) in zip(axes, PANELS.items()):
        for i, name in enumerate(names):
            item = summary["against_the_very_basic_baseline"][name][panel]
            draw_difference(ax, i, item, difference_color(item), capsize=3, markersize=6)
        left, right = ax.get_xlim()
        ax.axvspan(left, 0, color=LOWER_COLOR, alpha=0.06)
        ax.set_xlim(left, right)
        ax.axvline(0, color="black", linewidth=1)
        ax.set_yticks(range(len(names)), [NAMES[name] for name in names], fontsize=9)
        ax.set_ylim(len(names) - 0.5, -0.5)
        baseline = summary["outer_scores"]["very_basic_baselines"][panel]["log_loss"]
        ax.set_title(f"{title}\n(very basic baseline: {baseline:.3f})", fontsize=10)
    fig.text(0.5, 0.3 / height, "Log loss of the family minus that of the very basic baseline, paired by answer\n"
             "← lower: the family is better      higher: it is worse →", ha="center", va="bottom", fontsize=9)
    difference_legend(fig, "lower (better)", "higher (worse)")
    fig.suptitle("Each family against the very basic baseline, on the 5 outer folds (95% intervals; "
                 "from the lowest log loss on new wording down)", fontsize=11)
    fig.tight_layout(rect=(0, 0.75 / height, 1, 1 - 0.1 / height))
    fig.savefig(target, dpi=150)
    plt.close(fig)


def draw_tuning_curves(searches, target):
    """For one setting of each family, the lowest inner loss among the settings evaluated with each
    value, minus the fold's lowest; one line per outer fold, the chosen value circled, the values cut
    at CURVE_TOP drawn as triangles."""
    names = [name for name in CURVE_SETTINGS if name in searches]
    columns = 4
    fig, axes = plt.subplots(-(-len(names) // columns), columns, figsize=(13, 2.6 * -(-len(names) // columns)))
    for ax, name in zip(axes.flat, names):
        setting, log_scale, flexible_to_the_right = CURVE_SETTINGS[name]
        for fold, item in searches[name].items():
            lowest = min(loss for _, loss in item["inner_losses"])
            values = sorted({candidate[setting] for candidate, _ in item["inner_losses"]})
            profile = [min(loss for candidate, loss in item["inner_losses"] if candidate[setting] == value) - lowest
                       for value in values]
            line, = ax.plot(values, np.minimum(profile, CURVE_TOP), marker=".", linewidth=1, alpha=0.8,
                            label=fold.replace("outer_fold_", "fold "))
            cut = [value for value, loss in zip(values, profile) if loss > CURVE_TOP]
            ax.plot(cut, [CURVE_TOP] * len(cut), "^", color=line.get_color(), markersize=4)
            chosen = item["chosen"][setting]
            ax.plot(chosen, min(profile[values.index(chosen)], CURVE_TOP), "o", markerfacecolor="none",
                    color=line.get_color(), markersize=8)
        if log_scale:
            ax.set_xscale("log")
        if not flexible_to_the_right:
            ax.invert_xaxis()
        ax.set_ylim(-0.001, CURVE_TOP * 1.05)
        ax.set_title(NAMES[name], fontsize=9)
        ax.set_xlabel(f"{setting.replace('_', ' ')} (more flexible to the right)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("Inner log loss minus\nthe fold's lowest", fontsize=8)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Tuning curves: log loss on the new-wording answers of the 4 inner splits, along one setting of "
                 "each family\n(at each value, the lowest loss among the settings evaluated with it; circle: the value "
                 f"chosen; triangle: above {CURVE_TOP}, cut; left: too rigid, right: too flexible)", fontsize=10)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)


def draw_selection_optimism(summary, target):
    """Outer log loss minus inner log loss of the chosen settings, against the settings evaluated;
    a label is moved up when it would cover the one below it."""
    points = []  # [settings, gap, labels]: families at almost the same point share one label
    for name in summary["settings_evaluated_per_fold"]:
        if name == "very_basic_baselines":
            continue
        gap = (summary["outer_scores"][name]["new_wording"]["log_loss"]
               - summary["inner_log_loss_on_new_wording_pooled"][name])
        settings = summary["settings_evaluated_per_fold"][name]
        same = [point for point in points if point[0] == settings and abs(point[1] - gap) < SAME_POINT_GAP]
        if same:
            same[0][2].append(NAMES[name])
        else:
            points.append([settings, gap, [NAMES[name]]])
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    placed = []  # label heights in the column on the right
    for settings, gap, labels in sorted(points, key=lambda point: point[1]):
        color = "#7B3294" if any(NAMES[model] in labels for model in LANGUAGE_MODELS) else "#1F5FA8"
        ax.plot(settings, gap, "o", color=color)
        if settings < CROWDED_FROM:
            ax.annotate(", ".join(labels), (settings, gap), xytext=(settings * 1.15, gap), fontsize=8,
                        va="center", color=color)
            continue
        height = max([gap, *(other + LABEL_GAP for other in placed)])  # the crowded labels go in a column
        placed.append(height)
        ax.annotate(", ".join(labels), (settings, gap), xytext=(LABEL_COLUMN, height), fontsize=8, va="center",
                    color=color, arrowprops={"arrowstyle": "-", "color": "#BDBDBD", "linewidth": 0.7})
    ax.axhline(0, color="black", linewidth=1)
    ax.legend(handles=[plt.Line2D([], [], marker="o", color="#1F5FA8", linestyle="", label="tuned on the inner splits"),
                       plt.Line2D([], [], marker="o", color="#7B3294", linestyle="",
                                  label="language model: one fixed recipe, nothing chosen")],
              fontsize=8, loc="lower right")
    ax.set_xscale("log")
    ax.set_xlim(0.7, 5000)
    ax.set_xlabel("Settings evaluated on the inner splits, per outer fold (log scale; language models: one fixed recipe)",
                  fontsize=9)
    ax.set_ylabel("Outer minus inner log loss, new wording", fontsize=9)
    ax.set_title("Selection optimism: how much the inner score of the chosen setting promised too much\n"
                 "(above 0: the outer score is worse; inner fits use 3 of the 5 folds, outer fits 4)", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)


def summarize(rows):
    names = completed_families(FORECASTS, len(FOLDS) * len(rows))  # each row is scored by 1 outer and 4 inner splits
    forecasts = merged_forecasts({name: FORECASTS / f"{name}.csv.gz" for name in names}, rows)
    pairs = add_average_of_two(forecasts, inner_losses(forecasts, names))
    names.append("average_of_two")
    outer = forecasts[forecasts["split"].isin([outer_name(fold) for fold in FOLDS])].merge(
        rows[["activity_id", "earlier_answers"]], on="activity_id", validate="many_to_one")
    searches = {name: read_search(SEARCHES / f"{name}.json") for name in names if (SEARCHES / f"{name}.json").exists()}
    edges = {name: still_at_edges(name, search) for name, search in searches.items() if still_at_edges(name, search)}
    summary = {
        "families_completed": names,
        "families_not_completed": [name for name in FAMILY_ORDER if name not in names],
        "chosen_settings": {**{name: {fold: setting_for_json(item["chosen"]) for fold, item in search.items()}
                               for name, search in searches.items()},
                            "average_of_two": {fold: {"families": pair} for fold, pair in pairs.items()}},
        "widenings": {name: {fold: item["widenings"] for fold, item in search.items() if item["widenings"]}
                      for name, search in searches.items()},
        "grids": grids(searches),
        "still_at_an_edge": edges,
        "lowest_loss_at_an_edge": lowest_at_edges(searches, edges),
        # the language models are not tuned: one fixed recipe, evaluated on the inner splits too
        "settings_evaluated_per_fold": {**{name: float(np.mean([item["settings_evaluated"] for item in search.values()]))
                                           for name, search in searches.items()},
                                        **{name: 1.0 for name in names if name in LANGUAGE_MODELS}},
        "inner_log_loss_on_new_wording": inner_losses(forecasts, names),
        "inner_log_loss_on_new_wording_pooled": pooled_inner_losses(forecasts, names),
        "outer_scores": score_all(outer, names),
        "outer_log_loss_on_new_wording_by_fold": outer_losses_by_fold(outer, names),
        "against_the_very_basic_baseline": {name: compare(outer, name, "very_basic_baselines")
                                            for name in names if name != "very_basic_baselines"},
        "new_wording_by_earlier_answers": by_earlier_answers(outer, names),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "model_families_tables.md").write_text(tables(summary), encoding="utf-8")
    draw_family_scores(summary, OUTPUT / "model_families.png")
    draw_tuning_curves(searches, OUTPUT / "tuning_curves.png")
    draw_selection_optimism(summary, OUTPUT / "selection_optimism.png")
    summary = rounded(summary)  # tables and figures read the unrounded numbers, the JSON file these
    (OUTPUT / "model_families.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: summary["outer_scores"][name]["new_wording"]["log_loss"] for name in names}, indent=2))


def main(names):
    rows = dataset.development_rows()
    blocks = InputBlocks(rows, dataset.exercise_texts())
    for name in names or [family for family in TUNED_HERE if not (FORECASTS / f"{family}.csv.gz").exists()]:
        tune_family(name, rows, blocks)
    if not names:
        summarize(rows)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=ConvergenceWarning)  # MLPs with a weak penalty stop at the limit
    main(sys.argv[1:])
