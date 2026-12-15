"""Step 8: score the final model once on the test learners (protocol section 9).

Every family of step 6 is fitted on all development learners at its final setting (step 6, final
tuning) and forecasts the test learners; the average of two averages the same two families as in
step 6. A forecast of a test answer reads the same learner's earlier answers and their outcomes. The
language models' test forecasts come from their GPU run on all development rows
(language_models/README.md, the test run): without them for every language model, nothing is saved.

The test is opened once, for both studies: this step and step 8 of the report study are separate
scripts, and neither scores before both have saved their test forecasts with their SHA-256
(forecasting/evaluation/test_forecasts.py).

Two parts, run in this order and once:
  python other_studies/complete_study/step_08_score_the_test.py forecast
    fits every family, saves the test forecasts and writes their SHA-256 before any score exists;
  python other_studies/complete_study/step_08_score_the_test.py score
    scores, once both studies' test forecasts are saved and unchanged: the final model against the
    base rate, the best very basic baseline and the best other family on development (six p-values,
    Holm-adjusted), and, without correction, every score of every family, every other family against
    the final model, and the final model's loss and calibration by group.

Writes data/forecasts/other_studies/complete_study/step_08_score_the_test/test_forecasts.csv.gz and
results/other_studies/complete_study/step_08_score_the_test/: test_forecasts_sha256.json,
test_scores.json (every number), test_tables.md and test_comparisons.png."""

import json
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import pandas as pd  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis_settings import LANGUAGE_MODELS  # noqa: E402
from forecasting import paths  # noqa: E402
from forecasting.data import dataset  # noqa: E402
from forecasting.data.splits import test_split  # noqa: E402
from forecasting.evaluation import test_forecasts  # noqa: E402
from forecasting.evaluation.report_comparisons import (GROUPS_WITH_LEARNER_ACTIVITY, PANELS_COMPARED,  # noqa: E402
                                                       draw_primary_comparisons, group_calibration,
                                                       group_calibration_tables, primary_comparisons,
                                                       with_descriptions)
from forecasting.evaluation.reporting import (auc_text, compare, difference_with_interval,  # noqa: E402
                                              p_value_text, rounded, score_all)
from forecasting.features.input_blocks import InputBlocks  # noqa: E402
from other_studies.complete_study.model_families import (ALL_FOLDS, AVERAGE_OF_TWO_WEIGHTS, NAMES, TUNED_HERE, average_of_logits,  # noqa: E402
                                         make_family, read_search)

STEP_6 = paths.COMPLETE_STUDY_RESULTS / "step_06_choose_one_model"
LANGUAGE_MODEL_TESTS = paths.COMPLETE_STUDY_FORECASTS / "step_08_score_the_test" / "language_models"
OUTPUT = paths.COMPLETE_STUDY_RESULTS / "step_08_score_the_test"
LABELS = {**NAMES, "base_rate": "Base rate"}


def step_6_choice():
    return json.loads((STEP_6 / "choice.json").read_text(encoding="utf-8"))


def forecast_the_test():
    """Fit every family on the development learners, forecast the test learners, save with SHA-256."""
    if test_forecasts.saved("complete study"):
        sys.exit("The test forecasts of the complete study are already saved: nothing is fitted again.")
    choice = step_6_choice()
    missing = [name for name in choice["families_completed"]
               if name in LANGUAGE_MODELS and not (LANGUAGE_MODEL_TESTS / f"{name}.csv.gz").exists()]
    if missing:
        sys.exit(f"Nothing is saved: the test forecasts of {', '.join(missing)} are missing. Import their test runs "
                 "first (language_models/import_language_model_forecasts.py MODEL test).")
    table = test_forecasts.first_attempts_with_test_outcomes()
    blocks = InputBlocks(table, dataset.exercise_texts())
    split = test_split(table)
    test = table.loc[split[2], ["activity_id"]].reset_index(drop=True)
    test["base_rate"] = make_family("very_basic_baselines", table, blocks).forecast(split, {"baseline": "base_rate"})
    for name in (name for name in choice["families_completed"] if name != "average_of_two"):
        if name in TUNED_HERE:
            setting = read_search(STEP_6 / "final_tuning" / f"{name}.json")[ALL_FOLDS]["chosen"]
            test[name] = make_family(name, table, blocks).forecast(split, setting)
        else:
            forecasts = pd.read_csv(LANGUAGE_MODEL_TESTS / f"{name}.csv.gz").set_index("activity_id")["forecast"]
            test[name] = test["activity_id"].map(forecasts).to_numpy()
        print(f"{name}: test forecasts made", flush=True)
    pair = choice["final"]["settings_of_every_family"]["average_of_two"]["families"]
    test["average_of_two"] = average_of_logits([test[name] for name in pair], AVERAGE_OF_TWO_WEIGHTS)
    test_forecasts.save(test, "complete study")


def tables(summary):
    """The tables of other_studies/complete_study/RESULTS.md, from the unrounded numbers."""
    final = summary["final_model"]
    lines = [f"**Primary comparisons on the test: the final model, {LABELS[final]}, against the comparison models** "
             "(log loss of the final model minus that of the other, paired by answer, with a 95% learner-bootstrap "
             f"interval; p: Holm-adjusted over the {2 * len(summary['primary_comparisons'])} comparisons)", "",
             "| Compared with | New wording | p | All activities | p |", "| --- |" + " ---: |" * 4]
    for pair, item in summary["primary_comparisons"].items():
        lines.append(f"| {LABELS[pair.split(' minus ')[1]]} "
                     + "".join(f"| {difference_with_interval(item[panel])} "
                               f"| {p_value_text(item[panel]['p_value_holm'])} " for panel in PANELS_COMPARED) + "|")
    lines += ["", "**Scores on the test** (secondary)", "",
              "| Model | Log loss, new wording | Log loss, all | AUC, new wording | RMSE, new wording "
              "| Accuracy, new wording | Calibration error, new wording | Per-learner log loss, new wording |",
              "| --- |" + " ---: |" * 7]
    for name, score in summary["scores"].items():
        new, every = score["new_wording"], score["all_activities"]
        lines.append(f"| {LABELS[name]} | {new['log_loss']:.3f} | {every['log_loss']:.3f} | {auc_text(new['auc'])} "
                     f"| {new['rmse']:.3f} | {new['accuracy']:.3f} | {new['calibration_error']:.3f} "
                     f"| {new['per_learner_log_loss']:.3f} |")
    lines += ["", f"**Every other family against the final model, {LABELS[final]}** (secondary, without correction; "
              "the family minus the final model)", "", "| Family | New wording | All activities |",
              "| --- | ---: | ---: |"]
    lines += [f"| {LABELS[name]} | {difference_with_interval(item['new_wording'])} "
              f"| {difference_with_interval(item['all_activities'])} |"
              for name, item in summary["every_other_family_against_the_final_model"].items()]
    lines += group_calibration_tables(summary["group_calibration"], [final, "very_basic_baselines"],
                                      GROUPS_WITH_LEARNER_ACTIVITY, LABELS)
    return "\n".join(lines) + "\n"


def score_the_test():
    """Score the saved forecasts, once both studies have saved theirs."""
    choice = step_6_choice()
    saved = test_forecasts.read_for_scoring("complete study")
    table = test_forecasts.first_attempts_with_test_outcomes()
    forecasts = dataset.with_new_wording(saved.assign(split="test")).merge(
        table[["activity_id", "learner_id", "correct"]], on="activity_id", validate="one_to_one")
    forecasts = with_descriptions(forecasts, table, dataset.exercise_texts())
    names = choice["families_completed"]
    final = choice["final"]["chosen"]
    pairs = [(final, other) for other in ("base_rate", "very_basic_baselines", choice["final"]["best_other_family"])
             if other != final]
    summary = {
        "final_model": final,
        "primary_comparisons": primary_comparisons(forecasts, ["base_rate", *names], pairs),
        "scores": score_all(forecasts, ["base_rate", *names]),
        "every_other_family_against_the_final_model": {name: compare(forecasts, name, final)
                                                       for name in names if name != final},
        "group_calibration": group_calibration(forecasts, [final, "very_basic_baselines"],
                                               GROUPS_WITH_LEARNER_ACTIVITY),
    }
    (OUTPUT / "test_tables.md").write_text(tables(summary), encoding="utf-8")
    draw_primary_comparisons(summary, OUTPUT / "test_comparisons.png", "the test learners", LABELS)
    (OUTPUT / "test_scores.json").write_text(json.dumps(rounded(summary), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=ConvergenceWarning)  # MLPs with a weak penalty stop at the limit
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "forecast":
        forecast_the_test()
    elif part == "score":
        score_the_test()
    else:
        sys.exit("Usage: step_08_score_the_test.py forecast | score")
