"""Step 6: compare the models on development and recommend one (protocol of the report study, section 6).

Every comparison uses the nested outer forecasts of step 5: in each outer fold, the forecasts of the
setting chosen on that fold's inner splits.
- Primary: each main model against the very basic baseline, and the three pairs of main models, on new
  wording and on all activities; the 12 p-values are Holm-adjusted together.
- Secondary, without correction: each main model against the best literature baseline, every score,
  and the gain over the very basic baseline by exercise kind (the gain by history is in step 5).
- Recommended model: the rule of protocol section 8, from the very basic baseline through the
  literature baselines to the main models. In each outer fold it runs on the inner forecasts, and the
  model it chooses forecasts the outer fold: the five folds give the nested score of the procedure.
  The final recommendation runs the same rule on the final tuning, where every model chooses its
  setting on the 5 outer splits.

Usage, in two parts:
  python report_study/step_06_compare_on_development.py final_tuning [model ...]
    tunes these models, or every model whose final forecasts are missing, on the 5 outer splits
    (logistic before dkt; the language model chooses among the settings its GPU runs forecast);
  python report_study/step_06_compare_on_development.py compare
    the comparisons and the recommendation, once step 5's summary is up to date.

Writes data/forecasts/report_study/step_06_compare_on_development/final_tuning/<model>.csv.gz and
results/report_study/step_06_compare_on_development/: final_tuning/<model>.json (the search, with the
final setting that step 8 fits), comparison.json (every number), comparison_tables.md and
primary_comparisons.png."""

from collections import Counter
import json
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import pandas as pd  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis_settings import ALL_ACTIVITIES_TOLERANCE, FAMILY_MARGIN, MAIN_MODELS, REPORT_MODEL_ORDER  # noqa: E402
from forecasting import paths  # noqa: E402
from forecasting.data import dataset  # noqa: E402
from forecasting.data.splits import FOLDS, inner_names, outer_name, outer_split  # noqa: E402
from forecasting.evaluation.report_comparisons import (PANELS_COMPARED, draw_primary_comparisons,  # noqa: E402
                                                       gain_by_group, primary_comparisons, with_descriptions)
from forecasting.evaluation.reporting import (auc_text, compare, difference_with_interval,  # noqa: E402
                                              new_wording_log_losses, p_value_text, rounded, score_all)
from forecasting.evaluation.choice_rule import apply_rule  # noqa: E402
from forecasting.features.input_blocks import InputBlocks  # noqa: E402
from forecasting.models.families import ALL_FOLDS, FROM_LOGISTIC, merged_forecasts, read_search, setting_for_json  # noqa: E402
from forecasting.models.report_models import (LANGUAGE_MODEL_SETTINGS, NAMES, REPORT_MODELS_TUNED_HERE,  # noqa: E402
                                              dkt_three_seeds, make_report_family, search_name,
                                              tune_report_model)
from forecasting.models.tuning import setting_key  # noqa: E402

STEP_3_FORECASTS = paths.REPORT_STUDY_FORECASTS / "step_03_very_basic_baselines.csv.gz"
STEP_5_FORECASTS = paths.REPORT_STUDY_FORECASTS / "step_05_tune_models"
STEP_5_SUMMARY = paths.REPORT_STUDY_RESULTS / "step_05_tune_models" / "models.json"
OUTPUT = paths.REPORT_STUDY_RESULTS / "step_06_compare_on_development"
FINAL_SEARCHES = OUTPUT / "final_tuning"
FINAL_FORECASTS = paths.REPORT_STUDY_FORECASTS / "step_06_compare_on_development" / "final_tuning"


def save(table, path):
    """Write a forecast table compressed, the same bytes for the same table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, compression=paths.REPEATABLE_GZIP)


def tune_final(name, rows, blocks):
    """Tune the model on the 5 outer splits; save its forecasts there (DKT: also its three-seed
    average) and its search, with the chosen setting exact."""
    family = make_report_family(name, rows, blocks)
    splits = [outer_split(rows, outer) for outer in FOLDS]
    logistic = read_search(FINAL_SEARCHES / "logistic.json")[ALL_FOLDS]["chosen"] if name in FROM_LOGISTIC else None
    search, chosen, record = tune_report_model(name, family, rows, splits, logistic)
    forecasts = search.forecasts[setting_key(chosen)]
    tables = {name: [], "dkt_three_seeds": []}
    for split in splits:
        activities = rows.loc[split[2], "activity_id"].to_numpy()
        tables[name].append(pd.DataFrame({"split": split[0], "activity_id": activities,
                                          "forecast": forecasts[split[0]]}))
        if name == "dkt":
            tables["dkt_three_seeds"].append(pd.DataFrame({"split": split[0], "activity_id": activities, "forecast":
                                                           dkt_three_seeds(rows, blocks, split, chosen,
                                                                           forecasts[split[0]])}))
    for model, parts in tables.items():
        if parts:
            save(pd.concat(parts, ignore_index=True), FINAL_FORECASTS / f"{model}.csv.gz")
    FINAL_SEARCHES.mkdir(parents=True, exist_ok=True)
    (FINAL_SEARCHES / f"{name}.json").write_text(
        json.dumps({ALL_FOLDS: {**rounded(record), "chosen": record["chosen"]}}, indent=1) + "\n", encoding="utf-8")
    print(f"{name} {ALL_FOLDS}: {setting_for_json(chosen)}", flush=True)


def forecasts_of(folder, names, rows):
    """The models' forecasts in this folder, with the base rate of step 3 on the same splits."""
    merged = merged_forecasts({name: folder / f"{name}.csv.gz" for name in names}, rows)
    base_rate = pd.read_csv(STEP_3_FORECASTS, usecols=["split", "activity_id", "base_rate"])
    return merged.merge(base_rate, on=["split", "activity_id"], validate="one_to_one")


def step_5_models():
    """The models step 5 completed, as its summary last listed them (DKT with one seed left out)."""
    summary = json.loads(STEP_5_SUMMARY.read_text(encoding="utf-8"))
    return [name for name in summary["models_completed"] if name in REPORT_MODEL_ORDER], summary


def nested_procedure(forecasts, names):
    """The rule in each outer fold on the inner forecasts; the outer forecasts of the model it chose."""
    choices, parts = {}, []
    for outer in FOLDS:
        chosen, steps = apply_rule(forecasts[forecasts["split"].isin(inner_names(outer))], names)
        choices[outer_name(outer)] = {"chosen": chosen, "rule": steps}
        part = forecasts[forecasts["split"] == outer_name(outer)].copy()
        parts.append(part.assign(procedure=part[chosen]))
    return choices, pd.concat(parts, ignore_index=True)


def final_recommendation(rows, names):
    """The rule on the forecasts of the final tuning (5 outer splits), and its sensitivity to the margins."""
    forecasts = forecasts_of(FINAL_FORECASTS, names, rows)
    chosen, steps = apply_rule(forecasts, names)
    searches = {name: read_search(FINAL_SEARCHES / f"{search_name(name)}.json")[ALL_FOLDS]
                for name in names}
    return {"recommended": chosen, "rule": steps,
            "recommended_without_margins": apply_rule(forecasts, names, margin=0, tolerance=0)[0],
            "final_settings": {name: setting_for_json(search["chosen"]) for name, search in searches.items()},
            "log_loss_on_new_wording": new_wording_log_losses(forecasts, names)}


def tables(summary):
    """The tables of report_study/RESULTS.md, from the unrounded numbers."""
    lines = ["**Primary comparisons on the 5 outer folds** (first minus second model, log loss, paired by answer, "
             "with a 95% learner-bootstrap interval; folds: in how many of 5 the first is lower; p: Holm-adjusted "
             f"over the {2 * len(summary['primary_comparisons'])} comparisons)", "",
             "| Comparison | New wording | Folds | p | All activities | Folds | p |", "| --- |" + " ---: |" * 6]
    for pair, item in summary["primary_comparisons"].items():
        first, second = pair.split(" minus ")
        lines.append(f"| {NAMES[first]} − {NAMES[second]} "
                     + "".join(f"| {difference_with_interval(item[panel])} "
                               f"| {item[panel]['folds_lower_than_compared']} "
                               f"| {p_value_text(item[panel]['p_value_holm'])} " for panel in PANELS_COMPARED) + "|")
    best = summary["best_literature_baseline"]
    lines += ["", f"**Each main model against the best literature baseline, {NAMES[best]}** (secondary)", "",
              "| Main model | New wording | All activities |", "| --- | ---: | ---: |"]
    lines += [f"| {NAMES[name]} | {difference_with_interval(item['new_wording'])} "
              f"| {difference_with_interval(item['all_activities'])} |"
              for name, item in summary["against_the_best_literature_baseline"].items()]
    lines += ["", "**Scores on the 5 outer folds** (AUC: mean over the folds)", "",
              "| Model | Log loss, new wording | Log loss, all | AUC, new wording | RMSE, new wording "
              "| Accuracy, new wording | Calibration error, new wording | Calibration error, all |",
              "| --- |" + " ---: |" * 7]
    for name, score in summary["outer_scores"].items():
        new, every = score["new_wording"], score["all_activities"]
        lines.append(f"| {NAMES[name]} | {new['log_loss']:.3f} | {every['log_loss']:.3f} | {auc_text(new['auc'])} "
                     f"| {new['rmse']:.3f} | {new['accuracy']:.3f} | {new['calibration_error']:.3f} "
                     f"| {every['calibration_error']:.3f} |")
    kinds = summary["new_wording_by_exercise_kind"]
    lines += ["", "**Difference from the very basic baseline on new wording, by exercise kind** (secondary; first "
              "row: the baseline's log loss)", "",
              "| Model | " + " | ".join(f"{kind.replace('_', ' ')} ({item['answers']:,} answers)"
                                     for kind, item in kinds.items()) + " |", "| --- |" + " ---: |" * len(kinds),
              f"| {NAMES['very_basic_baselines']} | "
              + " | ".join(f"{item['reference_log_loss']:.3f}" for item in kinds.values()) + " |"]
    lines += [f"| {NAMES[name]} | " + " | ".join(difference_with_interval(item["differences"][name])
                                                 for item in kinds.values()) + " |"
              for name in next(iter(kinds.values()))["differences"]]
    nested = summary["nested_procedure"]
    lines += ["", "**Recommended model**", "",
              "Chosen by the rule in each outer fold: "
              + ", ".join(f"fold {fold}: {NAMES[nested['chosen_in_each_outer_fold'][outer_name(fold)]]}"
                          for fold in FOLDS)
              + f". Nested score of the procedure: {nested['outer_scores']['new_wording']['log_loss']:.3f} on new "
              f"wording, {nested['outer_scores']['all_activities']['log_loss']:.3f} on all activities.", "",
              "Final rule on the 5 development folds (a model replaces the current choice when lower on new wording "
              f"by at least {FAMILY_MARGIN} with an interval below 0, and not higher on all activities by more than "
              f"{ALL_ACTIVITIES_TOLERANCE}):", "",
              "| Model | Current choice | Difference, new wording | Difference, all | Replaces |",
              "| --- | --- | ---: | ---: | --- |"]
    final = summary["final"]
    lines += [f"| {NAMES[step['model']]} | {NAMES[step['current_choice']]} "
              f"| {difference_with_interval(step['new_wording'])} | {difference_with_interval(step['all_activities'])} "
              f"| {'yes' if step['replaces'] else 'no'} |" for step in final["rule"]]
    lines += ["", f"**Recommended:** {NAMES[final['recommended']]}, final setting "
              f"{json.dumps(final['final_settings'][final['recommended']])}. Without its margins the rule recommends "
              f"{NAMES[final['recommended_without_margins']]}."]
    return "\n".join(lines) + "\n"


def compare_models(rows):
    """The primary comparisons, the nested rule and the final rule: comparison.json and its tables."""
    names, step_5 = step_5_models()
    forecasts = forecasts_of(STEP_5_FORECASTS, names, rows)
    outer = forecasts[forecasts["split"].isin([outer_name(fold) for fold in FOLDS])]
    best = step_5["best_literature_baseline"]
    choices, procedure = nested_procedure(forecasts, names)
    chosen = {fold: item["chosen"] for fold, item in choices.items()}
    summary = {
        "models_compared": names,
        "primary_comparisons": primary_comparisons(outer, names),
        "best_literature_baseline": best,
        "against_the_best_literature_baseline": {name: compare(outer, name, best) for name in MAIN_MODELS
                                                 if name in names},
        "outer_scores": score_all(outer, ["base_rate", *names]),
        "new_wording_by_exercise_kind": gain_by_group(
            with_descriptions(outer, rows, dataset.exercise_texts()),
            ["very_basic_baselines", *(name for name in MAIN_MODELS if name in names)], "exercise_kind"),
        "nested_procedure": {"chosen_in_each_outer_fold": chosen, "times_chosen": dict(Counter(chosen.values())),
                             "outer_scores": score_all(procedure, ["procedure"])["procedure"],
                             "rule_in_each_outer_fold": {fold: item["rule"] for fold, item in choices.items()}},
        "final": final_recommendation(rows, names),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "comparison_tables.md").write_text(tables(summary), encoding="utf-8")
    draw_primary_comparisons(summary, OUTPUT / "primary_comparisons.png", "the 5 outer folds")
    settings = summary["final"]["final_settings"]
    summary = rounded(summary)
    summary["final"]["final_settings"] = settings  # exact, as in the search files
    (OUTPUT / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"nested choices: {chosen}; recommended: {summary['final']['recommended']}")


def main(part, names):
    rows = dataset.development_rows()
    if part == "final_tuning":
        missing = [name for name in REPORT_MODELS_TUNED_HERE if not (FINAL_FORECASTS / f"{name}.csv.gz").exists()
                   or (name == "dkt" and not (FINAL_FORECASTS / "dkt_three_seeds.csv.gz").exists())]
        if LANGUAGE_MODEL_SETTINGS.exists() and not (FINAL_FORECASTS / "language_model.csv.gz").exists():
            missing.append("language_model")
        blocks = InputBlocks(rows, dataset.exercise_texts())
        for name in names or missing:
            tune_final(name, rows, blocks)
    elif part == "compare":
        compare_models(rows)
    else:
        sys.exit("Usage: step_06_compare_on_development.py final_tuning [model ...] | compare")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    main(sys.argv[1] if len(sys.argv) > 1 else "", sys.argv[2:])
