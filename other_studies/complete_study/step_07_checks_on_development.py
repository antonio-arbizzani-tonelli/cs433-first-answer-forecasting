"""Step 7: checks on development (protocol section 10). They choose nothing.

The final model of step 6 at its final setting, the one chosen on the 5 outer splits; its outer
forecasts are those step 6 saved, and every refit uses the same setting. An average of two is refitted
as its two families, each at its own final setting. Only development learners are read.

- Over- and underfitting: validation curves of the logistic family's penalty C and number of text
  components per field (its other settings final): the log loss on its own fitting rows and on the
  outer fold; learning curves of the final model on 25% to 100% of the fitting learners, three draws.
- Errors: log loss and calibration of the final model and the very basic baseline by format, language,
  number of earlier answers, account class and learner activity (the learner's number of graded first
  answers, in the bins of the learner draw); the most confident errors.
- Mitigations (protocol section 11), each judged by the rule of section 8 on the inner forecasts of the
  final model refitted on every inner and outer split: a recalibration by learner history and by
  account class (Platt scaling per group), and, when the final model is logistic regression, indicators
  of 0, 1 and 2 earlier answers added to its inputs.
- Does the text matter: the final model refitted with the texts shuffled among exercises (one
  permutation, the same in every fold; every input read from a text changes with it).
- What the final model uses, when it is logistic regression: fitted on all development learners, its
  coefficients on standardized inputs (coefficient times the input's standard deviation), summed in
  absolute value by block, and their mean per input.
- Stability: on 10 repetitions of new 5-fold learner splits, drawn like the folds, every family tuned
  locally at its final setting and the average of two of each repetition, and the rule of
  section 8: the family it chooses in each repetition, and the final model's log loss. The language
  models need a GPU and are left out.
- Deployment: the learners who started after the 60th, 70th and 80th percentile of start dates, scored
  by the final model fitted on the learners who started before; and the topic categories with the most
  answers, each held out in turn: in each outer fold, the final model fitted without the category
  forecasts it, against the final model fitted with it.
- Robustness of the choice: the rule of section 8 on the forecasts of step 6, with the Brier score in
  place of the log loss, with the same margins and without them.

- The improvement of section 10 (defined in docs/CHANGES.md), when the final model is logistic regression: the product of each history summary with the indicator
  of each exercise format added to its inputs, judged like the mitigations. It changes nothing that
  follows.

Not in this script: the permutation importance asked for a final model other than logistic regression
(here the final model is logistic regression).

Usage:
  python other_studies/complete_study/step_07_checks_on_development.py repeated_splits [family ...]
    the fits of the stability check, the longest part: of these families, or of every family whose
    forecasts are missing; one command per family can run at the same time;
  python other_studies/complete_study/step_07_checks_on_development.py
    every check, after the missing fits of the stability check.

Writes data/forecasts/other_studies/complete_study/step_07_checks_on_development/repeated_splits/
(<family>.csv.gz) and results/other_studies/complete_study/step_07_checks_on_development/: checks.json
(every number), checks_tables.md, validation_curves.png, learning_curves.png and group_calibration.png."""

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
from analysis_settings import (ALL_ACTIVITIES_TOLERANCE, FAMILY_MARGIN,  # noqa: E402
                               LANGUAGE_MODELS, LATE_START_PERCENTILES, REPEATED_SPLITS, SEED,
                               TOPICS_HELD_OUT)
from forecasting import paths  # noqa: E402
from forecasting.data import dataset  # noqa: E402
from forecasting.data.learner_groups import development_folds  # noqa: E402
from forecasting.data.new_wording import WordingIndex  # noqa: E402
from forecasting.data.splits import FOLDS, NUMBER_OF_FOLDS, inner_splits, outer_name, outer_split  # noqa: E402
from forecasting.evaluation.choice_rule import apply_rule  # noqa: E402
from forecasting.evaluation.diagnostics import (confident_errors, draw_group_calibration,  # noqa: E402
                                                draw_learning_curves, judged_by_the_rule, learning_curves,
                                                mitigation_table, mitigations, shuffled_texts,
                                                with_first_answer_indicators, with_format_history_interactions)
from forecasting.evaluation.report_comparisons import (GROUPS_WITH_LEARNER_ACTIVITY, group_calibration,  # noqa: E402
                                                       group_calibration_tables, with_descriptions)
from forecasting.evaluation.reporting import (compare, difference, difference_with_interval,  # noqa: E402
                                              new_wording_log_losses, panels, rounded, score_all)
from forecasting.evaluation.scores import answer_brier, answer_log_loss  # noqa: E402
from forecasting.features.input_blocks import BLOCK_LETTERS, InputBlocks  # noqa: E402
from other_studies.complete_study.model_families import (ALL_FOLDS, AVERAGE_OF_TWO_WEIGHTS, NAMES, TUNED_HERE, average_of_logits,  # noqa: E402
                                         lowest_two, make_family, merged_forecasts, read_search)
from forecasting.models.logistic_regression import fitted_logistic  # noqa: E402

STEP_5_FORECASTS = paths.COMPLETE_STUDY_FORECASTS / "step_05_tune_model_families"
STEP_6 = paths.COMPLETE_STUDY_RESULTS / "step_06_choose_one_model"
FINAL_FORECASTS = paths.COMPLETE_STUDY_FORECASTS / "step_06_choose_one_model" / "final_tuning"
REPEATED = paths.COMPLETE_STUDY_FORECASTS / "step_07_checks_on_development" / "repeated_splits"
OUTPUT = paths.COMPLETE_STUDY_RESULTS / "step_07_checks_on_development"
LABELS = {**NAMES, "base_rate": "Base rate"}


def final_setting(name):
    return read_search(STEP_6 / "final_tuning" / f"{name}.json")[ALL_FOLDS]["chosen"]


def step_6_final():
    return json.loads((STEP_6 / "choice.json").read_text(encoding="utf-8"))


def rule_order(final):
    """The models in the order the rule of step 6 took them for the final choice."""
    return [final["rule"][0]["current_choice"], *(step["model"] for step in final["rule"])]


def combined(forecasts):
    """One family's forecasts as they are; two families' averaged as in step 6."""
    return forecasts[0] if len(forecasts) == 1 else average_of_logits(forecasts, AVERAGE_OF_TWO_WEIGHTS)


def final_members(final):
    """The family of the final model, or the two families of an average of two."""
    chosen = final["chosen"]
    return final["settings_of_every_family"][chosen]["families"] if chosen == "average_of_two" else [chosen]


class FinalModel:
    """Refits of the final model at its final setting: one family tuned locally, or the
    average of two of them."""

    def __init__(self, final, rows, blocks):
        self.members = final_members(final)
        if set(self.members) & set(LANGUAGE_MODELS):
            sys.exit("The final model includes a language model: its refits need a GPU.")
        self.families = {name: make_family(name, rows, blocks) for name in self.members}
        self.settings = {name: final_setting(name) for name in self.members}

    def forecast(self, split):
        return combined([self.families[name].forecast(split, self.settings[name]) for name in self.members])


# --- Splits other than the folds --------------------------------------------------------------------

def repeated_splits(rows):
    """The 10 × 5 learner splits of the stability check: folds drawn like the development folds (by
    activity bin, here of graded first answers), with a new seed for each repetition."""
    counts = rows.groupby("learner_id").size().to_dict()
    result = []
    for repetition in range(1, REPEATED_SPLITS + 1):
        fold = rows["learner_id"].map(development_folds(counts, SEED + repetition)).to_numpy()
        result += [(f"repetition_{repetition}_fold_{held_out}", fold != held_out, fold == held_out)
                   for held_out in range(1, NUMBER_OF_FOLDS + 1)]
    return result


def late_start_splits(rows):
    """For each percentile of LATE_START_PERCENTILES: fitted on the learners who started at or before
    it (start: the first exercise shown), scored on the others."""
    starts = rows.groupby("learner_id")["shown_at"].min().astype("int64")  # nanoseconds since 1970
    start = rows["learner_id"].map(starts).to_numpy()
    result = []
    for percentile in LATE_START_PERCENTILES:
        early = start <= np.percentile(starts, percentile)
        result.append((f"late_start_{percentile}", early, ~early))
    return result


def scored_table(rows, split, forecasts, index, earlier):
    """The scored rows of a split with their outcome, learner, new-wording flag and these forecasts."""
    name, fitting, scored = split
    table = rows.loc[scored, ["activity_id", "learner_id", "correct"]].assign(split=name).reset_index(drop=True)
    table["new_wording"] = index.new_wording(fitting.nonzero()[0], scored.nonzero()[0], earlier)
    return table.assign(**forecasts)


# --- Checks ---------------------------------------------------------------------------------------------

def validation_curves(rows, blocks):
    """The logistic family at its final setting with one setting changed over its final grid: mean log
    loss over the outer folds on the own fitting rows and on the outer fold (new wording and all)."""
    setting = final_setting("logistic")
    grid = read_search(STEP_6 / "final_tuning" / "logistic.json")[ALL_FOLDS]["final_grid"]
    result = {}
    for key in ("C", "components_per_field"):
        result[key] = {}
        for value in grid[key]:
            points = []
            changed = {**setting, key: value}
            for fold in FOLDS:
                split = outer_split(rows, fold)
                inputs = blocks.inputs(split, changed)
                model = fitted_logistic(inputs, blocks.correct, split[1], changed["C"])
                own = answer_log_loss(blocks.correct[split[1]], model.predict_proba(inputs[split[1]])[:, 1])
                losses = answer_log_loss(blocks.correct[split[2]], model.predict_proba(inputs[split[2]])[:, 1])
                new = dataset.new_wording_rows(split[0], rows["activity_id"])[split[2]]
                points.append([own.mean(), losses[new].mean(), losses.mean()])
            fitting_loss, new_loss, all_loss = np.mean(points, axis=0)
            result[key][str(value)] = {"fitting_rows": float(fitting_loss), "new_wording": float(new_loss),
                                       "all_activities": float(all_loss), "final": value == setting[key]}
    return result


def block_weights(rows, blocks):
    """The logistic family at its final setting, fitted on all development learners: for each block, the
    sum of the absolute coefficients on standardized inputs, its share of the total, and its inputs."""
    setting = final_setting("logistic")
    everyone = np.ones(len(rows), dtype=bool)
    split = ("all_development_learners", everyone, everyone)
    inputs = blocks.inputs(split, setting)
    weights = np.abs(fitted_logistic(inputs, blocks.correct, everyone, setting["C"]).coef_[0]) * inputs.std(axis=0)
    widths = [blocks.block(BLOCK_LETTERS[block], split, setting).shape[1] for block in setting["input_set"]]
    ends = np.cumsum(widths)
    return {block: {"inputs": width, "weight": float(weights[end - width:end].sum()),
                    "share": float(weights[end - width:end].sum() / weights.sum())}
            for block, width, end in zip(setting["input_set"], widths, ends)}


def on_every_split(rows, model, name):
    """The model's forecasts on the inner and outer splits of every fold, with the outcome, the learner
    and the new-wording flag (the mitigations are judged by the rule on the inner forecasts)."""
    parts = [pd.DataFrame({"split": split[0], "activity_id": rows.loc[split[2], "activity_id"].to_numpy(),
                           name: model.forecast(split)})
             for fold in FOLDS for split in [*inner_splits(rows, fold), outer_split(rows, fold)]]
    table = dataset.with_new_wording(pd.concat(parts, ignore_index=True))
    return table.merge(rows[["activity_id", "learner_id", "correct"]], on="activity_id", validate="many_to_one")


def outer_variant(rows, model, split_of_fold):
    """The model's forecasts on the outer folds, each fitted on the split split_of_fold(fold) returns."""
    parts = []
    for fold in FOLDS:
        split = split_of_fold(fold)
        parts.append(pd.DataFrame({"split": outer_name(fold), "variant": model.forecast(split),
                                   "activity_id": rows.loc[split[2], "activity_id"].to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def held_out_topics(rows, final_model, outer, name):
    """For each of the TOPICS_HELD_OUT largest topic categories: in each outer fold, the final model
    fitted without the category forecasts its outer rows, against the final model fitted with them; and
    the number of answers of the largest category not held out."""
    answers = rows["topic_category"].value_counts()
    result = {"largest_category_kept": int(answers.iloc[TOPICS_HELD_OUT]), "categories": {}}
    for topic in answers.index[:TOPICS_HELD_OUT]:
        in_topic = (rows["topic_category"] == topic).to_numpy()

        def without_topic(fold):
            split_name, fitting, scored = outer_split(rows, fold)
            return f"{split_name}_without_{topic}", fitting & ~in_topic, scored & in_topic
        variant = outer_variant(rows, final_model, without_topic)
        table = outer.merge(variant, on=["split", "activity_id"], validate="one_to_one")
        result["categories"][topic] = {panel: difference(part, "variant", name) for panel, part in panels(table).items()
                         if panel != "near_matches"}  # a category can have no near match in a fold
    return result


def late_start(rows, final_model, baseline_family, index, earlier):
    """Each late-start split: the scores of the final model and of the very basic baseline (at its final
    setting), and their paired difference."""
    baseline = final_setting("very_basic_baselines")
    result = {}
    for split in late_start_splits(rows):
        table = scored_table(rows, split, {"final_model": final_model.forecast(split),
                                           "very_basic_baselines": baseline_family.forecast(split, baseline)},
                             index, earlier)
        result[split[0]] = {"learners_fitted": int(rows.loc[split[1], "learner_id"].nunique()),
                            "learners_scored": int(rows.loc[split[2], "learner_id"].nunique()),
                            "scores": score_all(table, ["final_model", "very_basic_baselines"]),
                            "final_model_minus_very_basic_baseline": compare(table, "final_model",
                                                                             "very_basic_baselines")}
    return result


def fit_repeated_splits(rows, blocks, names):
    """Every family of `names` at its final setting on the repeated splits, saved per family."""
    splits = repeated_splits(rows)
    REPEATED.mkdir(parents=True, exist_ok=True)
    for name in names:
        family, setting = make_family(name, rows, blocks), final_setting(name)
        pd.concat([pd.DataFrame({"split": split[0], "activity_id": rows.loc[split[2], "activity_id"].to_numpy(),
                                 "forecast": family.forecast(split, setting)}) for split in splits],
                  ignore_index=True).to_csv(REPEATED / f"{name}.csv.gz", index=False, compression=paths.REPEATABLE_GZIP)
        print(f"{name}: repeated splits fitted", flush=True)


def stability(rows, names, final, index, earlier):
    """In each repetition: the average of two of its forecasts, the rule's choice, and the log loss of the
    final model (an average of two: of the final pair) on new wording and on all activities."""
    splits = repeated_splits(rows)
    wording = pd.concat([scored_table(rows, split, {}, index, earlier) for split in splits], ignore_index=True)
    forecasts = None
    for name in names:
        part = pd.read_csv(REPEATED / f"{name}.csv.gz").rename(columns={"forecast": name})
        forecasts = part if forecasts is None else forecasts.merge(part, on=["split", "activity_id"],
                                                                   validate="one_to_one")
    forecasts = forecasts.merge(wording, on=["split", "activity_id"], validate="one_to_one")
    forecasts["repetition"] = forecasts["split"].str.split("_").str[1].astype(int)
    members = final_members(final)
    result = {}
    for repetition, part in forecasts.groupby("repetition"):
        part = part.copy()
        pair = lowest_two(new_wording_log_losses(part, names))
        part["average_of_two"] = average_of_logits([part[name] for name in pair], AVERAGE_OF_TWO_WEIGHTS)
        chosen, _ = apply_rule(part, [*names, "average_of_two"])
        part["final_model"] = combined([part[name] for name in members])
        result[f"repetition_{repetition}"] = {
            "chosen": chosen, "average_of_two": pair,
            "final_model_log_loss": {"new_wording": new_wording_log_losses(part, ["final_model"])["final_model"],
                                     "all_activities": float(answer_log_loss(part["correct"],
                                                                             part["final_model"]).mean())}}
    return result


def brier_choice(rows, final):
    """The rule of section 8 on the forecasts of the final choice in step 6, with the Brier score."""
    names = rule_order(final)
    files = {name: (STEP_5_FORECASTS if name in LANGUAGE_MODELS else FINAL_FORECASTS) / f"{name}.csv.gz"
             for name in names}
    forecasts = merged_forecasts(files, rows)
    return {"chosen": apply_rule(forecasts, names, loss=answer_brier)[0],
            "chosen_without_margins": apply_rule(forecasts, names, margin=0, tolerance=0, loss=answer_brier)[0]}


# --- Tables and figures ---------------------------------------------------------------------------------

def tables(summary):
    """The tables of other_studies/complete_study/RESULTS.md, from the unrounded numbers."""
    final = summary["final_model"]
    lines = [f"**Final model: {LABELS[final]}**, at its final setting of step 6, on the 5 outer folds.", "",
             "**Validation curves of the logistic family** (log loss, mean of the 5 outer folds; *: final setting)",
             "", "| Setting | Value | Own fitting rows | Outer, new wording | Outer, all |",
             "| --- | ---: | ---: | ---: | ---: |"]
    lines += [f"| {key} | {value}{' *' if item['final'] else ''} | {item['fitting_rows']:.3f} "
              f"| {item['new_wording']:.3f} | {item['all_activities']:.3f} |"
              for key, curve in summary["validation_curves"].items() for value, item in curve.items()]
    lines += ["", "**Learning curves of the final model** (log loss, mean of the folds and draws)", "",
              "| Share of fitting learners | Own fitting rows | Outer, new wording | Outer, all |",
              "| ---: | ---: | ---: | ---: |"]
    lines += [f"| {share} | {item['fitting_rows']:.3f} | {item['new_wording']:.3f} | {item['all_activities']:.3f} |"
              for share, item in summary["learning_curves"].items()]
    lines += group_calibration_tables(summary["errors"]["by_group"], [final, "very_basic_baselines"],
                                      GROUPS_WITH_LEARNER_ACTIVITY, LABELS)
    lines += mitigation_table(summary["mitigations"], final, LABELS)
    if summary["improvement"]:
        lines += mitigation_table(summary["improvement"], final, LABELS,
                                  "The improvement of protocol section 10 for {model}** (docs/CHANGES.md: the weight "
                                  "of each history summary may differ by exercise format")
    topics = summary["held_out_topics"]
    lines += ["", "**Variants of the final model against it** (variant minus final model, log loss, paired by "
              "answer, 95% interval; above 0: the variant is worse). A topic is held out from the fitting learners "
              f"and scored on the outer fold; the {len(topics['categories'])} topic categories with the most answers "
              f"are held out, the next has {topics['largest_category_kept']} answers.", "",
              "| Variant | Answers | New wording | All activities |", "| --- | ---: | ---: | ---: |"]
    variants = {"texts shuffled among exercises": summary["texts_shuffled"],
                **{f"fitted without the topic {topic}": item for topic, item in topics["categories"].items()}}
    lines += [f"| {variant} | {item['all_activities']['answers']:,} | {difference_with_interval(item['new_wording'])} "
              f"| {difference_with_interval(item['all_activities'])} |" for variant, item in variants.items()]
    if summary["block_weights"]:
        lines += ["", "**What the final model uses** (logistic regression fitted on all development learners: absolute "
                  "coefficients on standardized inputs, summed by block, and their mean per input). A block with "
                  "more inputs collects a larger sum, so the shares are not a ranking of the blocks; the paired "
                  "differences of the feature study (step 4) are.", "",
                  "| Block | Inputs | Weight | Share | Mean per input |", "| --- | ---: | ---: | ---: | ---: |"]
        lines += [f"| {block.replace('_', ' ')} | {item['inputs']} | {item['weight']:.3f} | {item['share']:.0%} "
                  f"| {item['weight'] / item['inputs']:.3f} |" for block, item in summary["block_weights"].items()]
    lines += ["", "**Learners who started late** (fitted on the learners who started before the percentile of start "
              "dates; final model minus very basic baseline)", "",
              "| Percentile | Learners fitted | Learners scored | Final model, new wording | Final model, all "
              "| Difference, new wording | Difference, all |", "| ---: |" + " ---: |" * 6]
    for split, item in summary["late_start"].items():
        score, versus = item["scores"]["final_model"], item["final_model_minus_very_basic_baseline"]
        lines.append(f"| {split.split('_')[-1]} | {item['learners_fitted']} | {item['learners_scored']} "
                     f"| {score['new_wording']['log_loss']:.3f} | {score['all_activities']['log_loss']:.3f} "
                     f"| {difference_with_interval(versus['new_wording'])} "
                     f"| {difference_with_interval(versus['all_activities'])} |")
    chosen = [item["chosen"] for item in summary["stability"].values()]
    lines += ["", f"**Stability** ({REPEATED_SPLITS} repetitions of 5-fold learner splits, every family tuned "
              "locally at its final setting; the language models are left out)", "",
              "| Repetition | Chosen | Average of two | Final model, new wording | Final model, all |",
              "| ---: | --- | --- | ---: | ---: |"]
    for repetition, item in summary["stability"].items():
        loss = item["final_model_log_loss"]
        lines.append(f"| {repetition.split('_')[-1]} | {LABELS[item['chosen']]} "
                     f"| {' + '.join(LABELS[name] for name in item['average_of_two'])} "
                     f"| {loss['new_wording']:.3f} | {loss['all_activities']:.3f} |")
    lines += ["", f"The rule chooses the final model in {chosen.count(final)} of {len(chosen)} repetitions.", "",
              f"**Robustness of the choice.** With the Brier score in place of the log loss, the rule (margin "
              f"{FAMILY_MARGIN}, tolerance {ALL_ACTIVITIES_TOLERANCE}: the numbers of the log loss, stricter on the "
              "Brier scale, whose differences are smaller) chooses "
              f"{LABELS[summary['brier_choice']['chosen']]}; without margins, "
              f"{LABELS[summary['brier_choice']['chosen_without_margins']]}."]
    lines += ["", "**Most confident errors of the final model on new wording** (the answers with the highest log "
              "loss)", "", "| Format | Kind | Earlier answers | Forecast | Full credit |",
              "| --- | --- | ---: | ---: | ---: |"]
    lines += [f"| {item['format'].replace('_', ' ')} | {item['kind'].replace('_', ' ')} | {item['earlier_answers']} "
              f"| {item['forecast']:.3f} | {item['full_credit']} |" for item in summary["errors"]["most_confident"]]
    return "\n".join(lines) + "\n"


def draw_validation_curves(curves, target):
    """The logistic family's log loss by penalty and by text components, own fitting rows and outer fold."""
    fig, axes = plt.subplots(1, len(curves), figsize=(4.8 * len(curves), 3.6))
    for ax, (key, curve) in zip(axes, curves.items()):
        values = [float(value) for value in curve]
        for line, label in (("fitting_rows", "own fitting rows"), ("all_activities", "outer, all"),
                            ("new_wording", "outer, new wording")):
            ax.plot(values, [item[line] for item in curve.values()], marker="o", label=label)
        final = next(float(value) for value, item in curve.items() if item["final"])
        ax.axvline(final, color="grey", linestyle="--", linewidth=0.8)
        ax.set_xscale("log")
        ax.set_xlabel({"C": "Penalty C (larger: weaker penalty)",
                       "components_per_field": "Text components per field"}[key], fontsize=9)
        ax.set_ylabel("Log loss", fontsize=9)
        ax.legend(fontsize=8)
    fig.suptitle("Validation curves of the logistic family (dashed: final setting)", fontsize=11)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)


# --- Main -----------------------------------------------------------------------------------------------

def stability_families(final):
    """The families of the stability check, in the order of the rule: those tuned locally."""
    return [name for name in rule_order(final) if name in TUNED_HERE]


def main():
    rows = dataset.development_rows()
    texts = dataset.exercise_texts()
    blocks = InputBlocks(rows, texts)
    final = step_6_final()["final"]
    name = final["chosen"]
    names = stability_families(final)
    final_model = FinalModel(final, rows, blocks)
    fit_repeated_splits(rows, blocks, [family for family in names if not (REPEATED / f"{family}.csv.gz").exists()])
    forecasts = merged_forecasts({model: FINAL_FORECASTS / f"{model}.csv.gz"
                                  for model in dict.fromkeys([name, "very_basic_baselines"])}, rows)
    forecasts = with_descriptions(forecasts, rows, texts)
    new = forecasts[forecasts["new_wording"]]
    index = WordingIndex([texts[activity]["whole_text"] for activity in rows["activity_id"]])
    earlier = dataset.history_rows(rows)
    settings = {fold: final_setting(name) for fold in FOLDS}
    every_split = with_descriptions(on_every_split(rows, final_model, name), rows, texts)
    shuffled_model = FinalModel(final, rows, InputBlocks(rows, shuffled_texts(rows, texts)))
    shuffled = outer_variant(rows, shuffled_model, lambda fold: outer_split(rows, fold))
    summary = {
        "final_model": name,
        "validation_curves": validation_curves(rows, blocks),
        "learning_curves": learning_curves(lambda fold, split: final_model.forecast(split), rows),
        "mitigations": mitigations(
            every_split, name, GROUPS_WITH_LEARNER_ACTIVITY,
            with_first_answer_indicators(rows, blocks, settings) if name == "logistic" else None),
        "improvement": None if name != "logistic" else {"format_by_history_interactions": judged_by_the_rule(
            every_split.merge(with_format_history_interactions(rows, blocks, settings), on=["split", "activity_id"],
                              validate="one_to_one"), name, GROUPS_WITH_LEARNER_ACTIVITY)},
        "errors": {"by_group": group_calibration(forecasts, [name, "very_basic_baselines"],
                                                 GROUPS_WITH_LEARNER_ACTIVITY),
                   "most_confident": confident_errors(new, name)},
        "texts_shuffled": compare(forecasts.merge(shuffled, on=["split", "activity_id"], validate="one_to_one"),
                                  "variant", name),
        "block_weights": block_weights(rows, blocks) if name == "logistic" else None,
        "held_out_topics": held_out_topics(rows, final_model, forecasts, name),
        "late_start": late_start(rows, final_model, make_family("very_basic_baselines", rows, blocks), index,
                                 earlier),
        "stability": stability(rows, names, final, index, earlier),
        "brier_choice": brier_choice(rows, final),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "checks_tables.md").write_text(tables(summary), encoding="utf-8")
    draw_validation_curves(summary["validation_curves"], OUTPUT / "validation_curves.png")
    draw_learning_curves({name: summary["learning_curves"]}, OUTPUT / "learning_curves.png", LABELS)
    draw_group_calibration(summary["errors"]["by_group"], [name, "very_basic_baselines"],
                           GROUPS_WITH_LEARNER_ACTIVITY,
                           OUTPUT / "group_calibration.png", LABELS)
    (OUTPUT / "checks.json").write_text(json.dumps(rounded(summary), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=ConvergenceWarning)  # MLPs with a weak penalty stop at the limit
    if sys.argv[1:2] == ["repeated_splits"]:
        rows = dataset.development_rows()
        fit_repeated_splits(rows, InputBlocks(rows, dataset.exercise_texts()),
                            sys.argv[2:] or [family for family in stability_families(step_6_final()["final"])
                                             if not (REPEATED / f"{family}.csv.gz").exists()])
    elif not sys.argv[1:]:
        main()
    else:
        sys.exit("Usage: step_07_checks_on_development.py [repeated_splits [family ...]]")
