"""Step 6: choose one model with the rule of protocol section 8.

Nested choice: in each outer fold, the rule runs on the inner forecasts that step 5 saved (each
family's chosen setting on the fold's 4 inner splits). The family it chooses forecasts the outer
fold; the five folds together are the outer score of "try everything and keep the best". Every
family is then compared with this procedure (Holm-adjusted).

Final procedure: every family tuned locally is tuned once more with the 5 outer splits in
the place of the inner splits; the language models keep their outer forecasts of step 5. The same
rule on these forecasts gives the final model. The fits on all development learners are made in the test step.

Usage, in two parts:
  python other_studies/complete_study/step_06_choose_one_model.py tune [family ...]
    the final tuning of these families, or of every family whose final forecasts are missing (the
    logistic first: other families take its text settings; a family whose final file exists is not
    tuned again, so after the logistic is tuned again, delete the final files of the other families
    by hand); it can run before the language-model runs end;
  python other_studies/complete_study/step_06_choose_one_model.py choose
    the nested and the final choice, once every family is tuned and the step 5 summary is up to
    date (it builds the average of two).

Writes data/forecasts/other_studies/complete_study/step_06_choose_one_model/final_tuning/<family>.csv.gz
(the chosen setting's forecasts on the 5 outer splits) and nested_procedure.csv.gz;
results/other_studies/complete_study/step_06_choose_one_model/final_tuning/<family>.json (the search),
choice.json (every number), choice_tables.md (the tables of other_studies/complete_study/RESULTS.md)
and choice.png."""

from collections import Counter
import json
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis_settings import ALL_ACTIVITIES_TOLERANCE, FAMILY_MARGIN, LANGUAGE_MODELS  # noqa: E402
from forecasting import paths  # noqa: E402
from forecasting.data import dataset  # noqa: E402
from forecasting.data.splits import FOLDS, inner_names, outer_name, outer_split  # noqa: E402
from forecasting.evaluation.choice_rule import apply_rule  # noqa: E402
from forecasting.evaluation.reporting import (LOWER_COLOR, compare, difference_color,  # noqa: E402
                                              difference_legend, difference_with_interval, draw_difference,
                                              new_wording_log_losses, rounded, score_all)
from forecasting.evaluation.scores import holm, paired_p_value  # noqa: E402
from forecasting.features.input_blocks import InputBlocks  # noqa: E402
from other_studies.complete_study.model_families import (ALL_FOLDS, AVERAGE_OF_TWO_WEIGHTS, FROM_LOGISTIC, NAMES, TUNED_HERE,  # noqa: E402
                                         average_of_logits, completed_families, lowest_two, make_family,
                                         merged_forecasts, read_search, setting_for_json, tune_on_splits)
from forecasting.models.tuning import first_lowest, setting_key  # noqa: E402

STEP_5_FORECASTS = paths.COMPLETE_STUDY_FORECASTS / "step_05_tune_model_families"
STEP_5_SUMMARY = paths.COMPLETE_STUDY_RESULTS / "step_05_tune_model_families" / "model_families.json"
OUTPUT = paths.COMPLETE_STUDY_RESULTS / "step_06_choose_one_model"
FINAL_SEARCHES = OUTPUT / "final_tuning"
FORECASTS = paths.COMPLETE_STUDY_FORECASTS / "step_06_choose_one_model"
FINAL_FORECASTS = FORECASTS / "final_tuning"
PANELS_COMPARED = {"new_wording": "new wording", "all_activities": "all activities"}


def tune_final(name, rows, blocks):
    """Tune the family on the 5 outer splits; save its forecasts there and its search."""
    family = make_family(name, rows, blocks)
    splits = [outer_split(rows, outer) for outer in FOLDS]
    logistic = read_search(FINAL_SEARCHES / "logistic.json")[ALL_FOLDS]["chosen"] if name in FROM_LOGISTIC else None
    search, chosen, record = tune_on_splits(name, family, rows, splits, logistic)
    forecasts = search.forecasts[setting_key(chosen)]
    FINAL_FORECASTS.mkdir(parents=True, exist_ok=True)
    pd.concat([pd.DataFrame({"split": split, "activity_id": rows.loc[scored, "activity_id"].to_numpy(),
                             "forecast": forecasts[split]}) for split, _, scored in splits],
              ignore_index=True).to_csv(FINAL_FORECASTS / f"{name}.csv.gz", index=False,
                                        compression=paths.REPEATABLE_GZIP)
    FINAL_SEARCHES.mkdir(parents=True, exist_ok=True)
    (FINAL_SEARCHES / f"{name}.json").write_text(json.dumps({ALL_FOLDS: search_for_json(record)}, indent=1) + "\n",
                                                 encoding="utf-8")
    print(f"{name} {ALL_FOLDS}: {setting_for_json(chosen)}", flush=True)


def search_for_json(record):
    """The search record for its file: losses rounded to 5 decimals, settings exact, since the test step
    refits from them and a widened value can be below 0.00001."""
    return {**rounded(record), "chosen": record["chosen"], "final_grid": record["final_grid"],
            "inner_losses": [[setting, round(loss, 5)] for setting, loss in record["inner_losses"]]}


def step_5_families(rows):
    """The families completed in step 5 and the average of two, as its summary last built them."""
    names = completed_families(STEP_5_FORECASTS, len(FOLDS) * len(rows)) + ["average_of_two"]
    summary = json.loads(STEP_5_SUMMARY.read_text(encoding="utf-8"))
    if summary["families_completed"] != names:
        sys.exit("The step 5 summary is out of date: run "
                 "other_studies/complete_study/step_05_tune_model_families.py first.")
    return names


def nested_choice(rows, names):
    """The rule in each outer fold on the inner forecasts, and the chosen family's outer forecasts."""
    forecasts = merged_forecasts({name: STEP_5_FORECASTS / f"{name}.csv.gz" for name in names}, rows)
    choices, outer_parts = {}, []
    for outer in FOLDS:
        chosen, steps = apply_rule(forecasts[forecasts["split"].isin(inner_names(outer))], names)
        choices[outer_name(outer)] = {"chosen": chosen, "rule": steps}
        part = forecasts[forecasts["split"] == outer_name(outer)].copy()
        outer_parts.append(part.assign(procedure=part[chosen]))
    outer = pd.concat(outer_parts, ignore_index=True)
    FORECASTS.mkdir(parents=True, exist_ok=True)
    outer[["split", "activity_id", "procedure"]].rename(columns={"procedure": "forecast"}).to_csv(
        FORECASTS / "nested_procedure.csv.gz", index=False, compression=paths.REPEATABLE_GZIP)
    return choices, outer


def against_the_procedure(outer, names):
    """Every family minus the procedure on the outer folds, with Holm-adjusted p-values over all
    families and both panels."""
    result = {}
    for name in names:
        item = compare(outer, name, "procedure")
        for panel in PANELS_COMPARED:
            part = outer[outer["new_wording"]] if panel == "new_wording" else outer
            item[panel]["p_value"] = paired_p_value(part["correct"], part[name], part["procedure"], part["learner_id"])
        result[name] = item
    keys = [(name, panel) for name in names for panel in PANELS_COMPARED]
    for (name, panel), adjusted in zip(keys, holm([result[name][panel]["p_value"] for name, panel in keys])):
        result[name][panel]["p_value_holm"] = adjusted
    return result


def best_other_family(losses, chosen, names):
    """The comparison family of protocol section 9: the lowest log loss on new wording among the
    families other than the final model, the very basic baselines and the average of two; ties
    within the setting tie go to the simpler family (names are in the order of simplicity)."""
    others = [name for name in names if name not in (chosen, "very_basic_baselines", "average_of_two")]
    return first_lowest(others, [losses[name] for name in others])


def final_choice(rows, names):
    """The rule on the forecasts of the final tuning (5 outer splits)."""
    files = {name: (STEP_5_FORECASTS if name in LANGUAGE_MODELS else FINAL_FORECASTS) / f"{name}.csv.gz"
             for name in names if name != "average_of_two"}
    forecasts = merged_forecasts(files, rows)  # the language models' inner splits drop out here
    pair = lowest_two(new_wording_log_losses(forecasts, files))
    forecasts["average_of_two"] = average_of_logits([forecasts[name] for name in pair], AVERAGE_OF_TWO_WEIGHTS)
    forecasts[["split", "activity_id", "average_of_two"]].rename(columns={"average_of_two": "forecast"}).to_csv(
        FINAL_FORECASTS / "average_of_two.csv.gz", index=False, compression=paths.REPEATABLE_GZIP)
    chosen, steps = apply_rule(forecasts, names)
    losses = new_wording_log_losses(forecasts, names)
    settings = {name: setting_for_json(read_search(FINAL_SEARCHES / f"{name}.json")[ALL_FOLDS]["chosen"])
                for name in names if name in TUNED_HERE}
    settings.update({name: "fixed recipe" for name in names if name in LANGUAGE_MODELS})
    settings["average_of_two"] = {"families": pair}
    return {"chosen": chosen, "setting": settings[chosen], "rule": steps,
            "chosen_without_margins": apply_rule(forecasts, names, margin=0, tolerance=0)[0],
            "best_other_family": best_other_family(losses, chosen, names),
            "log_loss_on_new_wording": losses, "settings_of_every_family": settings}


def tables(summary):
    """The tables of other_studies/complete_study/RESULTS.md, from the unrounded numbers."""
    names, against = summary["families_completed"], summary["against_the_procedure"]
    chosen = summary["nested"]["chosen_in_each_outer_fold"]
    procedure = summary["nested"]["procedure_outer_scores"]
    lines = ["**Nested choice: the family the rule chose in each outer fold**", "",
             "| " + " | ".join(f"Fold {fold}" for fold in FOLDS) + " |", "|" + " --- |" * len(FOLDS),
             "| " + " | ".join(NAMES[chosen[outer_name(fold)]] for fold in FOLDS) + " |", "",
             f"Outer log loss of the procedure: {procedure['new_wording']['log_loss']:.3f} on new wording, "
             f"{procedure['all_activities']['log_loss']:.3f} on all activities.", "",
             "**Every family against the procedure on the 5 outer folds** (difference: family minus procedure, "
             "paired by answer, with a 95% learner-bootstrap interval; p: Holm-adjusted over all families and both "
             "panels; chosen: in how many outer folds the rule chose the family)", "",
             "| Family | Chosen | Difference, new wording | p | Difference, all | p |", "| --- |" + " ---: |" * 5]
    for name in names:
        item = against[name]
        lines.append(f"| {NAMES[name]} | {summary['nested']['times_chosen'].get(name, 0)} "
                     + "".join(f"| {difference_with_interval(item[panel])} | {item[panel]['p_value_holm']:.3f} "
                               for panel in PANELS_COMPARED) + "|")
    final = summary["final"]
    lines += ["", "**Final procedure: the rule on the 5 development folds** (each family minus the current choice; "
              f"it replaces it when lower on new wording by at least {FAMILY_MARGIN} with an interval below 0 and not "
              f"higher on all activities by more than {ALL_ACTIVITIES_TOLERANCE})", "",
              "| Family | Current choice | Difference, new wording | Difference, all | Replaces |",
              "| --- | --- | ---: | ---: | --- |"]
    lines += [f"| {NAMES[step['model']]} | {NAMES[step['current_choice']]} "
              f"| {difference_with_interval(step['new_wording'])} | {difference_with_interval(step['all_activities'])} "
              f"| {'yes' if step['replaces'] else 'no'} |" for step in final["rule"]]
    lines += ["", f"**Final model:** {NAMES[final['chosen']]}, setting {json.dumps(final['setting'])}.", "",
              f"**Best other family** (compared with the final model on the test, protocol section 9): "
              f"{NAMES[final['best_other_family']]}.", "",
              "**Sensitivity** (protocol section 8; only reported: the choice stays that of the rule). The rule "
              f"without its margins chooses {NAMES[final['chosen_without_margins']]}. The families by their outer "
              "log loss on new wording in step 5: " + ", ".join(f"{NAMES[name]} {loss:.3f}" for name, loss
                                                in summary["ranking_by_nested_outer_score"].items()) + "."]
    return "\n".join(lines) + "\n"


def draw_against_the_procedure(summary, target):
    """Every family minus the nested procedure, in log loss, with 95% intervals, on new wording and
    on all activities; green: lower, red: higher, grey: not distinguishable; the number of outer
    folds where the rule chose the family after its name."""
    names = summary["families_completed"]
    times = summary["nested"]["times_chosen"]
    labels = [NAMES[name] + (f" (chosen in {times[name]} of {len(FOLDS)})" if name in times else "") for name in names]
    height = 0.32 * len(names) + 2.2  # inches
    fig, axes = plt.subplots(1, 2, figsize=(12, height), sharey=True)
    for ax, (panel, title) in zip(axes, PANELS_COMPARED.items()):
        for i, name in enumerate(names):
            item = summary["against_the_procedure"][name][panel]
            draw_difference(ax, i, item, difference_color(item), capsize=3, markersize=6)
        left, right = ax.get_xlim()
        ax.axvspan(left, 0, color=LOWER_COLOR, alpha=0.06)
        ax.set_xlim(left, right)
        ax.axvline(0, color="black", linewidth=1)
        ax.set_yticks(range(len(names)), labels, fontsize=9)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_title(title.capitalize(), fontsize=10)
    fig.text(0.5, 0.3 / height, "Log loss of the family minus that of the nested procedure, paired by answer\n"
             "← lower: the family is better      higher: it is worse →", ha="center", va="bottom", fontsize=9)
    difference_legend(fig, "lower (better)", "higher (worse)")
    fig.suptitle("Each family against the procedure \"try every family, keep the one the rule chooses\", on the "
                 "5 outer folds (95% intervals)", fontsize=11)
    fig.tight_layout(rect=(0, 0.75 / height, 1, 1 - 0.1 / height))
    fig.savefig(target, dpi=150)
    plt.close(fig)


def choose(rows):
    names = step_5_families(rows)
    choices, outer = nested_choice(rows, names)
    chosen = {fold: item["chosen"] for fold, item in choices.items()}
    summary = {
        "families_completed": names,
        "nested": {"chosen_in_each_outer_fold": chosen, "times_chosen": dict(Counter(chosen.values())),
                   "procedure_outer_scores": score_all(outer, ["procedure"])["procedure"],
                   "rule_in_each_outer_fold": {fold: item["rule"] for fold, item in choices.items()}},
        "against_the_procedure": against_the_procedure(outer, names),
        "ranking_by_nested_outer_score": dict(sorted(new_wording_log_losses(outer, names).items(),
                                                     key=lambda item: item[1])),
        "final": final_choice(rows, names),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "choice_tables.md").write_text(tables(summary), encoding="utf-8")
    draw_against_the_procedure(summary, OUTPUT / "choice.png")
    settings = {key: summary["final"][key] for key in ("setting", "settings_of_every_family")}
    summary = rounded(summary)  # tables and figures read the unrounded numbers, the JSON file these
    summary["final"].update(settings)  # settings exact, as in the search files
    (OUTPUT / "choice.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"nested choices: {chosen}; final model: {summary['final']['chosen']}")


def main(part, names):
    rows = dataset.development_rows()
    if part == "tune":
        names = names or [family for family in TUNED_HERE if not (FINAL_FORECASTS / f"{family}.csv.gz").exists()]
        blocks = InputBlocks(rows, dataset.exercise_texts())
        for name in names:
            tune_final(name, rows, blocks)
    elif part == "choose":
        choose(rows)
    else:
        sys.exit("Usage: step_06_choose_one_model.py tune [family ...] | choose")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=ConvergenceWarning)  # MLPs with a weak penalty stop at the limit
    main(sys.argv[1] if len(sys.argv) > 1 else "", sys.argv[2:])
