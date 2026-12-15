"""Step 7: diagnostics of the main models on development (protocol of the report study, sections 7 and 9).

For each main model, on the nested outer forecasts of step 5 unless said otherwise:
- overfitting by choice: the outer against the inner log loss of the chosen settings (step 5);
- overfitting by fit: the log loss on the model's own fitting rows against the outer log loss, and, for
  logistic regression and DKT, learning curves on 25% to 100% of the fitting learners;
- calibration on new wording and on all activities;
- errors by format, by exercise kind and by the learner's number of earlier answers, and the most
  confident errors;
- use of the text: logistic regression without block T and with the exercise texts shuffled among
  exercises, DKT without exercise features, the language model trained with the texts shuffled (and
  zero-shot);
- practical size: how far the forecasts on new wording move from the format rate's;
- the language model's seed: its fits of the outer splits again with a second seed, against the first
  seed, and logistic regression against the second seed and against the average of the two (this
  chooses nothing);
- ethical risk (protocol section 11): calibration by group of earlier answers, account class, format,
  language and learner activity, with each group's numbers of learners and answers; for the recommended model, the
  mitigations (recalibration by learner history and by account class, and first-answer indicators),
  each judged by the margins of the choice rule.

Refits use each outer fold's chosen setting of step 5. DKT's refits average its three seeds, except the
learning curves, which use its first seed.

Usage: python report_study/step_07_diagnostics.py (after step 6)
Writes, in results/report_study/step_07_diagnostics/: diagnostics.json (every number),
diagnostics_tables.md, calibration.png, learning_curves.png and group_calibration.png."""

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis_settings import DKT_SEEDS, FORECAST_DISTANCE, MAIN_MODELS  # noqa: E402
from forecasting import paths  # noqa: E402
from forecasting.data import dataset  # noqa: E402
from forecasting.data.splits import FOLDS, outer_name, outer_split  # noqa: E402
from forecasting.evaluation.diagnostics import (confident_errors, distance_from_format_rate,  # noqa: E402
                                                draw_group_calibration, draw_learning_curves, errors_by_group,
                                                learning_curves, mitigation_table, mitigations, reliability,
                                                shuffled_texts, with_first_answer_indicators)
from forecasting.evaluation.reporting import (compare, difference_with_interval, panels, rounded,  # noqa: E402
                                              score_all)
from forecasting.evaluation.report_comparisons import (GROUPS, GROUPS_WITH_LEARNER_ACTIVITY,  # noqa: E402
                                                       group_calibration,
                                                       group_calibration_tables, with_descriptions)
from forecasting.evaluation.scores import answer_log_loss  # noqa: E402
from forecasting.features.input_blocks import InputBlocks  # noqa: E402
from forecasting.models.families import make_family, merged_forecasts, read_search  # noqa: E402
from forecasting.models.report_models import LANGUAGE_MODEL_CONTROLS, NAMES, average_of_logits, search_name  # noqa: E402

STEP_5 = paths.REPORT_STUDY_RESULTS / "step_05_tune_models"
STEP_5_FORECASTS = paths.REPORT_STUDY_FORECASTS / "step_05_tune_models"
STEP_6_SUMMARY = paths.REPORT_STUDY_RESULTS / "step_06_compare_on_development" / "comparison.json"
OUTPUT = paths.REPORT_STUDY_RESULTS / "step_07_diagnostics"
ERROR_GROUPS = {"exercise_format": "Format", "exercise_kind": "Exercise kind", "history_group": "Earlier answers"}


# --- Refits of the chosen settings -------------------------------------------------------------

def chosen_settings(name):
    """{outer fold number: the setting step 5 chose there} (DKT's three seeds share its search)."""
    search = read_search(STEP_5 / "search" / f"{search_name(name)}.json")
    return {fold: search[outer_name(fold)]["chosen"] for fold in FOLDS}


def refit(name, rows, blocks, split, setting, seeds=DKT_SEEDS):
    """The forecast of the scored rows of `split` by the model at this setting (DKT: averaged over `seeds`)."""
    if name == "dkt_three_seeds":
        return average_of_logits([make_family("dkt", rows, blocks, seed).forecast(split, setting) for seed in seeds])
    return make_family(name, rows, blocks).forecast(split, setting)


def overfitting_by_fit(name, rows, blocks, outer):
    """Log loss on the model's own fitting rows and on the outer fold (all activities), per outer fold.
    The fitting rows are scored under another split name, so that no forecast is taken from a cache."""
    result = {}
    for fold, setting in chosen_settings(name).items():
        split_name, fitting, _ = outer_split(rows, fold)
        own = refit(name, rows, blocks, (f"{split_name}_own_fitting_rows", fitting, fitting), setting)
        scored = outer[outer["split"] == split_name]
        result[split_name] = {"fitting_rows": float(answer_log_loss(rows.loc[fitting, "correct"], own).mean()),
                              "outer_fold": float(answer_log_loss(scored["correct"], scored[name]).mean())}
    return result


def without_text(name, rows, blocks, outer):
    """The outer forecasts of the model refitted without the text: logistic without block T, DKT
    without exercise features. None when the chosen settings never use the text."""
    parts, used = [], False
    for fold, setting in chosen_settings(name).items():
        if name == "logistic":
            changed = {**setting, "input_set": tuple(block for block in setting["input_set"] if block != "text")}
        else:
            changed = {**setting, "exercise_features": False}
        used = used or changed != setting
        split = outer_split(rows, fold)
        forecast = refit(name, rows, blocks, split, changed) if changed != setting else outer.loc[
            outer["split"] == split[0], name].to_numpy()
        parts.append(pd.DataFrame({"split": split[0], "activity_id": rows.loc[split[2], "activity_id"].to_numpy(),
                                   "variant": forecast}))
    return pd.concat(parts, ignore_index=True) if used else None


def with_texts_shuffled(name, rows, texts, outer):
    """The outer forecasts of the model refitted at its chosen settings with every exercise's texts
    replaced by another exercise's: the text measures of S, block T and the neighbours of R all change."""
    blocks = InputBlocks(rows, shuffled_texts(rows, texts))
    parts = []
    for fold, setting in chosen_settings(name).items():
        split = outer_split(rows, fold)
        parts.append(pd.DataFrame({"split": split[0], "activity_id": rows.loc[split[2], "activity_id"].to_numpy(),
                                   "variant": refit(name, rows, blocks, split, setting)}))
    return pd.concat(parts, ignore_index=True)


def language_model_seeds(outer, second):
    """The language model's second seed on the outer splits: its difference from the first seed, the
    average of the two seeds' logits against the first, and, if logistic regression is a main model, its
    difference from the second seed and from the average."""
    merged = outer.merge(second.rename(columns={"forecast": "second_seed"})[["split", "activity_id", "second_seed"]],
                         on=["split", "activity_id"], validate="one_to_one")
    merged["two_seeds"] = average_of_logits([merged["language_model"], merged["second_seed"]])
    result = {"second_seed_minus_first": compare(merged, "second_seed", "language_model"),
              "two_seeds_minus_first": compare(merged, "two_seeds", "language_model")}
    if "logistic" in merged:
        result["logistic_minus_second_seed"] = compare(merged, "logistic", "second_seed")
        result["logistic_minus_two_seeds"] = compare(merged, "logistic", "two_seeds")
    return result


# --- Tables and figures --------------------------------------------------------------------------

def tables(summary):
    """The tables of report_study/RESULTS.md, from the unrounded numbers."""
    names = summary["main_models"]
    lines = ["**Overfitting** (log loss; inner: the chosen settings on their inner splits; outer: the 5 outer "
             "folds; own fitting rows: the outer fits scored on the rows they were fitted on, mean of the folds)", "",
             "| Model | Inner, new wording | Outer, new wording | Own fitting rows, all | Outer, all |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for name in names:
        choice, fit = summary["overfitting_by_choice"][name], summary["overfitting_by_fit"].get(name)
        own = (f"{np.mean([item['fitting_rows'] for item in fit.values()]):.3f} "
               f"| {np.mean([item['outer_fold'] for item in fit.values()]):.3f}") if fit else "| "
        lines.append(f"| {NAMES[name]} | {choice['inner']:.3f} | {choice['outer']:.3f} | {own} |")
    lines += ["", "**Learning curves** (log loss, mean of the folds and draws; DKT with its first seed only)", "",
              "| Model | Share of fitting learners | Own fitting rows | Outer, new wording | Outer, all |",
              "| --- | ---: | ---: | ---: | ---: |"]
    lines += [f"| {'DKT, first seed' if name == 'dkt_three_seeds' else NAMES[name]} | {share} | {item['fitting_rows']:.3f} | {item['new_wording']:.3f} "
              f"| {item['all_activities']:.3f} |"
              for name, curve in summary["learning_curves"].items() for share, item in curve.items()]
    lines += ["", "**Use of the text** (variant minus model, log loss, paired by answer, 95% interval)", "",
              "| Model | Variant | New wording | All activities |", "| --- | --- | ---: | ---: |"]
    for name, variants in summary["use_of_the_text"].items():
        for variant, item in variants.items():
            lines.append(f"| {NAMES[name]} | {variant.replace('_', ' ')} | "
                         + (f"{difference_with_interval(item['new_wording'])} "
                            f"| {difference_with_interval(item['all_activities'])} |"
                            if item else "the chosen settings never read the text | |"))
    if summary.get("language_model_seeds"):
        lines += ["", "**Seed of the language model** (log loss, paired by answer, 95% interval; first seed: the "
                  "fits of steps 5 and 6; two seeds: the average of their logits)", "",
                  "| Difference | New wording | All activities |", "| --- | ---: | ---: |"]
        lines += [f"| {label.replace('_', ' ')} | {difference_with_interval(item['new_wording'])} "
                  f"| {difference_with_interval(item['all_activities'])} |"
                  for label, item in summary["language_model_seeds"].items()]
    for column, title in ERROR_GROUPS.items():
        groups = summary["errors_on_new_wording"][column]
        lines += ["", f"**Log loss on new wording by {title.lower()}**", "",
                  f"| {title} | Answers | " + " | ".join(NAMES[name] for name in summary["error_models"]) + " |",
                  "| --- | ---: |" + " ---: |" * len(summary["error_models"])]
        lines += [f"| {group.replace('_', ' ')} | {item['answers']:,} | "
                  + " | ".join(f"{item[name]:.3f}" for name in summary["error_models"]) + " |"
                  for group, item in groups.items()]
    lines += ["", f"**Distance from the format rate on new wording** (share of answers whose forecast differs from "
              f"the format rate's by more than {FORECAST_DISTANCE}; 10th and 90th percentiles of the forecasts)", "",
              "| Model | Share beyond | 10th percentile | 90th percentile |", "| --- | ---: | ---: | ---: |"]
    lines += [f"| {NAMES[name]} | {item['share_beyond_distance']:.2f} | {item['percentiles_10_90'][0]:.2f} "
              f"| {item['percentiles_10_90'][1]:.2f} |" for name, item in summary["distance_from_format_rate"].items()]
    lines += group_calibration_tables(summary["group_calibration"], summary["calibrated_models"],
                                      GROUPS_WITH_LEARNER_ACTIVITY, NAMES)
    lines += mitigation_table(summary["mitigations"], summary["recommended_model"], NAMES)
    return "\n".join(lines) + "\n"


def draw_calibration(summary, target):
    """Reliability of each main model on new wording and on all activities."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, panel in zip(axes, ("new_wording", "all_activities")):
        ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=0.8)
        for name in summary["main_models"]:
            bins = summary["calibration"][name][panel]
            ax.plot([b["mean_forecast"] for b in bins], [b["share_correct"] for b in bins], marker="o",
                    label=NAMES[name])
        ax.set_title(panel.replace("_", " ").capitalize(), fontsize=10)
        ax.set_xlabel("Mean forecast in the bin", fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Share with full credit", fontsize=9)
    axes[0].legend(fontsize=8)
    fig.suptitle("Calibration on the 5 outer folds (ten equal-width bins)", fontsize=11)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)


# --- Main ----------------------------------------------------------------------------------------

def main():
    rows = dataset.development_rows()
    texts = dataset.exercise_texts()
    blocks = InputBlocks(rows, texts)
    step_5 = json.loads((STEP_5 / "models.json").read_text(encoding="utf-8"))
    recommended = json.loads(STEP_6_SUMMARY.read_text(encoding="utf-8"))["final"]["recommended"]
    names = [name for name in MAIN_MODELS if name in step_5["models_completed"]]
    error_models = ["very_basic_baselines", *names]
    shown = sorted({*error_models, recommended}, key=[*error_models, recommended].index)
    forecasts = merged_forecasts({name: STEP_5_FORECASTS / f"{name}.csv.gz" for name in shown}, rows)
    forecasts = with_descriptions(forecasts, rows, texts)
    outer = forecasts[forecasts["split"].isin([outer_name(fold) for fold in FOLDS])]
    new = outer[outer["new_wording"]]

    use_of_text = {}
    for name in names:
        if name == "language_model":
            controls = pd.read_csv(LANGUAGE_MODEL_CONTROLS)
            use_of_text[name] = {}
            for control, part in controls.groupby("control"):
                if control in ("fitting_rows", "second_seed"):
                    continue
                merged = outer.merge(part.rename(columns={"forecast": "variant"})[["split", "activity_id", "variant"]],
                                     on=["split", "activity_id"], validate="one_to_one")
                use_of_text[name][control] = compare(merged, "variant", name)
        else:
            variant = without_text(name, rows, blocks, outer)
            label = "without_block_T" if name == "logistic" else "without_exercise_features"
            use_of_text[name] = {label: None if variant is None else compare(
                outer.merge(variant, on=["split", "activity_id"], validate="one_to_one"), "variant", name)}
            if name == "logistic":
                use_of_text[name]["texts_shuffled_among_exercises"] = compare(outer.merge(
                    with_texts_shuffled(name, rows, texts, outer), on=["split", "activity_id"], validate="one_to_one"),
                    "variant", name)

    indicators = (with_first_answer_indicators(rows, blocks, chosen_settings("logistic"))
                  if recommended == "logistic" else None)

    # The main models and the recommended one, if it is not a main model (protocol section 11).
    calibrated = list(dict.fromkeys([*names, recommended]))
    summary = {
        "main_models": names,
        "recommended_model": recommended,
        "calibrated_models": calibrated,
        "overfitting_by_choice": {name: {"inner": step_5["inner_log_loss_on_new_wording"][name],
                                         "outer": step_5["outer_scores"][name]["new_wording"]["log_loss"]}
                                  for name in names},
        "overfitting_by_fit": {name: overfitting_by_fit(name, rows, blocks, outer) for name in names
                               if name != "language_model"},
        "learning_curves": {name: learning_curves(
            lambda fold, split, name=name, settings=chosen_settings(name): refit(
                name, rows, blocks, split, settings[fold], seeds=DKT_SEEDS[:1]), rows)
            for name in names if name != "language_model"},
        "calibration": {name: {panel: reliability(part, name) for panel, part in panels(outer).items()}
                        for name in names},
        "scores": score_all(outer, shown),
        "error_models": error_models,
        "errors_on_new_wording": {"exercise_format": errors_by_group(new, error_models, "exercise_format"),
                                  "exercise_kind": errors_by_group(new, error_models, "exercise_kind"),
                                  "history_group": errors_by_group(new, error_models, "history_group")},
        "most_confident_errors": {name: confident_errors(new, name) for name in names},
        "use_of_the_text": use_of_text,
        "distance_from_format_rate": distance_from_format_rate(new, names),
        "group_calibration": group_calibration(outer, calibrated, GROUPS_WITH_LEARNER_ACTIVITY),
        "mitigations": mitigations(forecasts, recommended, GROUPS, indicators),
    }
    if "language_model" in names:
        controls = pd.read_csv(LANGUAGE_MODEL_CONTROLS)
        second = controls[controls["control"] == "second_seed"]
        if len(second):
            summary["language_model_seeds"] = language_model_seeds(outer, second)
        own = controls[controls["control"] == "fitting_rows"].merge(rows[["activity_id", "correct"]], on="activity_id")
        if len(own):
            scored = {split: part for split, part in outer.groupby("split")}
            summary["overfitting_by_fit"]["language_model"] = {
                split: {"fitting_rows": float(answer_log_loss(part["correct"], part["forecast"]).mean()),
                        "outer_fold": float(answer_log_loss(scored[split]["correct"],
                                                            scored[split]["language_model"]).mean())}
                for split, part in own.groupby("split")}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "diagnostics_tables.md").write_text(tables(summary), encoding="utf-8")
    draw_calibration(summary, OUTPUT / "calibration.png")
    draw_learning_curves(summary["learning_curves"], OUTPUT / "learning_curves.png", NAMES)
    draw_group_calibration(summary["group_calibration"], calibrated, GROUPS_WITH_LEARNER_ACTIVITY, OUTPUT / "group_calibration.png", NAMES)
    (OUTPUT / "diagnostics.json").write_text(json.dumps(rounded(summary), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    main()
