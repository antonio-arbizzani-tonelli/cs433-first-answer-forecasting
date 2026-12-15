"""Step 8: score the models once on the test learners (protocol of the report study, section 8).

Every model is fitted on all development learners at its final setting (step 6) and forecasts the
test learners. A forecast of a test answer, like every forecast of the study, reads the same
learner's earlier answers and their outcomes; this is the only use of the test outcomes before the
scores. The language model's test forecasts come from its GPU run at its final setting, with its two seeds:
the first is the main model, as on development; the second and the average of their logits are compared
with it and with logistic regression, without correction, as in step 7.

Two parts, run in this order and once:
  python report_study/step_08_score_the_test.py forecast
    fits every model, saves the test forecasts and writes their SHA-256 before any score exists;
  python report_study/step_08_score_the_test.py score
    once the complete study has also saved its test forecasts (its step 8) and both still match their
    SHA-256 (forecasting/evaluation/test_forecasts.py), scores: the 12 primary comparisons of section 6,
    Holm-adjusted together, and, without correction, every score, each main model against the best
    literature baseline, the gain by history and by exercise kind, and calibration by group.

Writes data/forecasts/report_study/step_08_score_the_test/test_forecasts.csv.gz, the trained logistic
regression and DKT in data/trained_models/ (each with its setting, see the README of the report study),
and results/report_study/step_08_score_the_test/: test_forecasts_sha256.json, test_scores.json (every
number), test_tables.md and test_comparisons.png."""

import json
from pathlib import Path
import pickle
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import pandas as pd  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis_settings import DKT_SEEDS, MAIN_MODELS, REPORT_MODEL_ORDER  # noqa: E402
from forecasting import paths  # noqa: E402
from forecasting.data import dataset  # noqa: E402
from forecasting.data.splits import test_split  # noqa: E402
from forecasting.evaluation import test_forecasts  # noqa: E402
from forecasting.evaluation.report_comparisons import (GROUPS_WITH_LEARNER_ACTIVITY, PANELS_COMPARED,  # noqa: E402
                                                       draw_primary_comparisons, gain_by_group,
                                                       group_calibration, group_calibration_tables,
                                                       primary_comparisons, with_descriptions)
from forecasting.evaluation.reporting import (auc_text, compare, difference_with_interval,  # noqa: E402
                                              p_value_text, rounded, score_all)
from forecasting.features.input_blocks import InputBlocks  # noqa: E402
from forecasting.models.families import ALL_FOLDS, make_family, read_search, setting_for_json  # noqa: E402
from forecasting.models.report_models import (LANGUAGE_MODEL_TEST, LANGUAGE_MODEL_TEST_SECOND_SEED,  # noqa: E402
                                              NAMES, average_of_logits, search_name)

STEP_6 = paths.REPORT_STUDY_RESULTS / "step_06_compare_on_development"
OUTPUT = paths.REPORT_STUDY_RESULTS / "step_08_score_the_test"


def final_setting(name):
    search = read_search(STEP_6 / "final_tuning" / f"{search_name(name)}.json")
    return search[ALL_FOLDS]["chosen"]


def save_trained_model(name, setting, model):
    """The model fitted on every development learner and its setting, in data/trained_models/<name>.pkl:
    the scikit-learn logistic regression, or DKT's network weights, one PyTorch state dict per seed."""
    paths.TRAINED_MODELS.mkdir(parents=True, exist_ok=True)
    with open(paths.TRAINED_MODELS / f"{name}.pkl", "wb") as file:
        pickle.dump({"setting": setting_for_json(setting), "model": model}, file)


def forecast_the_test():
    """Fit every model on the development learners, forecast the test learners, save with SHA-256."""
    if test_forecasts.saved("report study"):
        sys.exit("The test forecasts of the report study are already saved: nothing is fitted again.")
    missing = [path.name for path in (LANGUAGE_MODEL_TEST, LANGUAGE_MODEL_TEST_SECOND_SEED) if not path.exists()]
    if missing:
        sys.exit(f"Nothing is saved: the language model's {' and '.join(missing)} are missing. Import its two "
                 "test runs first (report_study/large_language_model/import_forecasts.py test).")
    models = json.loads((STEP_6 / "comparison.json").read_text(encoding="utf-8"))["models_compared"]
    table = test_forecasts.first_attempts_with_test_outcomes()
    blocks = InputBlocks(table, dataset.exercise_texts())
    split = test_split(table)
    test = table.loc[split[2], ["activity_id"]].reset_index(drop=True)
    test["base_rate"] = make_family("very_basic_baselines", table, blocks).forecast(split, {"baseline": "base_rate"})
    for name in models:
        if name == "language_model":
            for column, path in ((name, LANGUAGE_MODEL_TEST), ("language_model_second_seed", LANGUAGE_MODEL_TEST_SECOND_SEED)):
                forecasts = pd.read_csv(path).set_index("activity_id")["forecast"]
                test[column] = test["activity_id"].map(forecasts).to_numpy()
            test["language_model_two_seeds"] = average_of_logits([test[name], test["language_model_second_seed"]])
        elif name == "dkt_three_seeds":
            setting = final_setting(name)
            families = [make_family("dkt", table, blocks, seed) for seed in DKT_SEEDS]
            test[name] = average_of_logits([family.forecast(split, setting) for family in families])
            save_trained_model(name, setting, [family.trained_weights for family in families])
        else:
            family = make_family(name, table, blocks)
            test[name] = family.forecast(split, final_setting(name))
            if name == "logistic":
                save_trained_model(name, final_setting(name), family.fitted_model)
        print(f"{name}: test forecasts made", flush=True)
    test_forecasts.save(test, "report study")


def tables(summary):
    """The tables of report_study/RESULTS.md, from the unrounded numbers."""
    lines = ["**Primary comparisons on the test** (first minus second model, log loss, paired by answer, with a 95% "
             f"learner-bootstrap interval; p: Holm-adjusted over the {2 * len(summary['primary_comparisons'])} "
             "comparisons)", "", "| Comparison | New wording | p | All activities | p |", "| --- |" + " ---: |" * 4]
    for pair, item in summary["primary_comparisons"].items():
        first, second = pair.split(" minus ")
        lines.append(f"| {NAMES[first]} − {NAMES[second]} "
                     + "".join(f"| {difference_with_interval(item[panel])} "
                               f"| {p_value_text(item[panel]['p_value_holm'])} " for panel in PANELS_COMPARED) + "|")
    lines += ["", "**Scores on the test** (secondary)", "",
              "| Model | Log loss, new wording | Log loss, all | AUC, new wording | Calibration error, new wording "
              "| Calibration error, all |", "| --- |" + " ---: |" * 5]
    for name, score in summary["scores"].items():
        new, every = score["new_wording"], score["all_activities"]
        lines.append(f"| {NAMES[name]} | {new['log_loss']:.3f} | {every['log_loss']:.3f} | {auc_text(new['auc'])} "
                     f"| {new['calibration_error']:.3f} | {every['calibration_error']:.3f} |")
    best = summary["best_literature_baseline"]
    lines += ["", f"**Each main model against the best literature baseline on development, {NAMES[best]}**", "",
              "| Main model | New wording | All activities |", "| --- | ---: | ---: |"]
    lines += [f"| {NAMES[name]} | {difference_with_interval(item['new_wording'])} "
              f"| {difference_with_interval(item['all_activities'])} |"
              for name, item in summary["against_the_best_literature_baseline"].items()]
    for key, title in (("new_wording_by_history", "the learner's number of earlier answers"),
                       ("new_wording_by_exercise_kind", "exercise kind")):
        groups = summary[key]
        lines += ["", f"**Difference from the very basic baseline on new wording, by {title}** (first row: the "
                  "baseline's log loss)", "",
                  "| Model | " + " | ".join(f"{group.replace('_', ' ')} ({item['answers']:,})"
                                         for group, item in groups.items()) + " |",
                  "| --- |" + " ---: |" * len(groups),
                  f"| {NAMES['very_basic_baselines']} | "
                  + " | ".join(f"{item['reference_log_loss']:.3f}" for item in groups.values()) + " |"]
        lines += [f"| {NAMES[name]} | " + " | ".join(difference_with_interval(item["differences"][name])
                                                     for item in groups.values()) + " |"
                  for name in next(iter(groups.values()))["differences"]]
    lines += ["", "**Seed of the language model** (first minus second, log loss; first seed: the main model)", "",
              "| Difference | New wording | All activities |", "| --- | ---: | ---: |"]
    lines += [f"| {NAMES[item['first']]} − {NAMES[item['compared_with']]} "
              f"| {difference_with_interval(item['new_wording'])} | {difference_with_interval(item['all_activities'])} |"
              for item in summary["language_model_seeds"].values()]
    lines += group_calibration_tables(summary["group_calibration"], summary["calibrated_models"],
                                      GROUPS_WITH_LEARNER_ACTIVITY, NAMES)
    return "\n".join(lines) + "\n"


def language_model_seeds(forecasts):
    """The second seed and the average of the two seeds' logits, against the first seed and logistic regression."""
    pairs = [("language_model_second_seed", "language_model"), ("language_model_two_seeds", "language_model"),
             ("logistic", "language_model_second_seed"), ("logistic", "language_model_two_seeds")]
    return {f"{first} minus {second}": {"first": first, **compare(forecasts, first, second)}
            for first, second in pairs}


def score_the_test():
    """The test scores of the report study, from the saved test forecasts and the test outcomes."""
    saved = test_forecasts.read_for_scoring("report study")
    table = test_forecasts.first_attempts_with_test_outcomes()
    forecasts = dataset.with_new_wording(saved.assign(split="test")).merge(
        table[["activity_id", "learner_id", "correct"]], on="activity_id", validate="one_to_one")
    forecasts = with_descriptions(forecasts, table, dataset.exercise_texts())
    names = [name for name in REPORT_MODEL_ORDER if name in forecasts]
    comparison = json.loads((STEP_6 / "comparison.json").read_text(encoding="utf-8"))
    best = comparison["best_literature_baseline"]
    main_models = [name for name in MAIN_MODELS if name in names]
    recommended = comparison["final"]["recommended"]
    calibrated = list(dict.fromkeys([*main_models, recommended]))
    summary = {
        "calibrated_models": calibrated,
        "primary_comparisons": primary_comparisons(forecasts, names),
        "scores": score_all(forecasts, ["base_rate", *names]),
        "best_literature_baseline": best,
        "against_the_best_literature_baseline": {name: compare(forecasts, name, best) for name in main_models},
        "new_wording_by_history": gain_by_group(forecasts, ["very_basic_baselines", *main_models], "history_group"),
        "new_wording_by_exercise_kind": gain_by_group(forecasts, ["very_basic_baselines", *main_models], "exercise_kind"),
        "group_calibration": group_calibration(forecasts, calibrated, GROUPS_WITH_LEARNER_ACTIVITY),
        "language_model_seeds": language_model_seeds(forecasts),
    }
    summary["scores"].update(score_all(forecasts, ["language_model_second_seed", "language_model_two_seeds"]))
    (OUTPUT / "test_tables.md").write_text(tables(summary), encoding="utf-8")
    draw_primary_comparisons(summary, OUTPUT / "test_comparisons.png", "the test learners")
    (OUTPUT / "test_scores.json").write_text(json.dumps(rounded(summary), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "forecast":
        forecast_the_test()
    elif part == "score":
        score_the_test()
    else:
        sys.exit("Usage: step_08_score_the_test.py forecast | score")
