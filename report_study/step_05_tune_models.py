"""Step 5: tune the reference and main models on the 25 development splits (protocol of the report
study, sections 3 to 5).

In each outer fold, a model chooses its setting on the fold's 4 inner splits (lowest log loss on new
wording, ties to the simpler setting, the grid widened at a chosen edge), then the chosen setting
forecasts the outer fold.
- The very basic baselines, BKT, Rasch, AFM, PFA, logistic regression and DKT are tuned here, with the
  code the two studies share. DKT takes the logistic's text settings of the same outer fold; its
  chosen setting is fitted again with two more seeds on the same splits, and the three logits are
  averaged.
- The large language model runs on a GPU, which forecasts every setting
  of its grid on the 25 splits. Its setting is chosen here in the same way, among the settings it ran.

Usage: python report_study/step_05_tune_models.py [model ...]
With names, only these models are tuned (logistic before dkt). Without names, every model whose
forecasts are missing is tuned, then the summary is built from every completed model.

Writes the forecasts of each model (chosen setting, inner and outer splits) to
data/forecasts/report_study/step_05_tune_models/<model>.csv.gz, its search to
results/report_study/step_05_tune_models/search/<model>.json, then, in the same folder, models.json
(every number), models_tables.md (the tables of report_study/RESULTS.md), models_against_baseline.png
and tuning_curves.png."""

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
from analysis_settings import LITERATURE_BASELINES, REPORT_MODEL_ORDER  # noqa: E402
from forecasting import paths  # noqa: E402
from forecasting.data import dataset  # noqa: E402
from forecasting.data.splits import FOLDS, inner_names, inner_splits, outer_name, outer_split  # noqa: E402
from forecasting.evaluation.report_comparisons import gain_by_group, with_descriptions  # noqa: E402
from forecasting.evaluation.reporting import (LOWER_COLOR, PANELS, compare, difference_color,  # noqa: E402
                                              difference_legend, difference_with_interval, draw_difference,
                                              new_wording_log_losses, rounded, score_all)
from forecasting.features.input_blocks import InputBlocks  # noqa: E402
from forecasting.models.families import (FROM_LOGISTIC, logistic_setting_matters, merged_forecasts,  # noqa: E402
                                         read_search, setting_for_json, setting_from_json)
from forecasting.models.report_models import (LANGUAGE_MODEL_SETTINGS, NAMES, REPORT_MODELS_TUNED_HERE,  # noqa: E402
                                              dkt_three_seeds, make_report_family, search_name,
                                              tune_report_model)
from forecasting.models.tuning import setting_key  # noqa: E402

OUTPUT = paths.REPORT_STUDY_RESULTS / "step_05_tune_models"
SEARCHES = OUTPUT / "search"
FORECASTS = paths.REPORT_STUDY_FORECASTS / "step_05_tune_models"


def save_forecasts(name, parts):
    """One model's forecasts of the 25 splits, in one file that steps 6 and 7 read."""
    FORECASTS.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).to_csv(FORECASTS / f"{name}.csv.gz", index=False,
                                               compression=paths.REPEATABLE_GZIP)


def tune_model(name, rows, blocks):
    """Tune in every outer fold; save the forecasts and the search (DKT: also its three-seed average)."""
    family = make_report_family(name, rows, blocks)
    record, parts, averaged = {}, [], []
    for outer in FOLDS:
        splits, outer_fold_split = inner_splits(rows, outer), outer_split(rows, outer)
        logistic = (read_search(SEARCHES / "logistic.json")[outer_name(outer)]["chosen"]
                    if name in FROM_LOGISTIC else None)
        search, chosen, record[outer_name(outer)] = tune_report_model(name, family, rows, splits, logistic)
        forecasts = {**search.forecasts[setting_key(chosen)],
                     outer_fold_split[0]: family.forecast(outer_fold_split, chosen)}
        for split in [*splits, outer_fold_split]:
            activities = rows.loc[split[2], "activity_id"].to_numpy()
            parts.append(pd.DataFrame({"split": split[0], "activity_id": activities, "forecast": forecasts[split[0]]}))
            if name == "dkt":
                averaged.append(pd.DataFrame({"split": split[0], "activity_id": activities, "forecast":
                                              dkt_three_seeds(rows, blocks, split, chosen, forecasts[split[0]])}))
        print(f"{name} {outer_name(outer)}: {setting_for_json(chosen)}", flush=True)
    save_forecasts(name, parts)
    if averaged:
        save_forecasts("dkt_three_seeds", averaged)
    SEARCHES.mkdir(parents=True, exist_ok=True)
    # The chosen settings stay exact: a widened penalty can be below the rounding of the losses.
    exact = {fold: {**rounded(item), "chosen": item["chosen"]} for fold, item in record.items()}
    (SEARCHES / f"{name}.json").write_text(json.dumps(exact, indent=1) + "\n", encoding="utf-8")


def completed_models(rows):
    """The models whose forecast file covers the 25 splits (each row is scored by 1 outer and 4 inner
    splits), in the order of simplicity; DKT with one seed last, as a secondary result."""
    expected = len(FOLDS) * len(rows)
    return [name for name in (*REPORT_MODEL_ORDER, "dkt") if (FORECASTS / f"{name}.csv.gz").exists()
            and len(pd.read_csv(FORECASTS / f"{name}.csv.gz")) == expected]


def inner_log_losses(forecasts, names):
    """{model: log loss on the new-wording answers of the 20 inner splits pooled}."""
    inner = forecasts[forecasts["split"].isin([split for fold in FOLDS for split in inner_names(fold)])]
    return new_wording_log_losses(inner, names)


def setting_text(name, setting):
    """A chosen setting without the settings it does not read: those DKT takes from the logistic, and
    the logistic's text or neighbour settings when its input set has no T or R."""
    runtime = setting_from_json(setting)
    kept = {key: value for key, value in setting.items() if key not in FROM_LOGISTIC.get(name, ())
            and (name != "logistic" or logistic_setting_matters(key, runtime))}
    return ", ".join(f"{key.replace('_', ' ')} {value}" for key, value in kept.items())


def tables(summary):
    """The tables of report_study/RESULTS.md, from the unrounded numbers."""
    names = summary["models_completed"]
    lines = ["**Scores on the 5 outer folds** (settings: evaluated per outer fold, mean of the 5; inner: the log loss "
             "of the chosen settings on their inner splits, pooled; difference: the model minus the very basic "
             "baseline chosen in each outer fold, paired by answer, with a 95% learner-bootstrap interval, below 0: "
             "the model is better; folds: in how many of the 5 the model is lower. DKT, three seeds: DKT's chosen "
             "settings fitted with three seeds, so it has no search of its own and its inner log loss is that of "
             "the three-seed average at the setting chosen with one seed)", "",
             "| Model | Settings | Inner log loss, new wording | Log loss, new wording | Difference, new wording "
             "| Folds | Log loss, near matches | Log loss, all | Difference, all | AUC, new wording "
             "| Calibration error, new wording |", "| --- |" + " ---: |" * 10]
    for name in names:
        score = summary["outer_scores"][name]
        versus = summary["against_the_very_basic_baseline"].get(name)
        settings = summary["settings_evaluated_per_fold"].get(name)
        lines.append(f"| {NAMES[name]} | {f'{settings:.0f}' if settings else ''} "
                     f"| {summary['inner_log_loss_on_new_wording'][name]:.3f} "
                     f"| {score['new_wording']['log_loss']:.3f} "
                     f"| {difference_with_interval(versus['new_wording']) if versus else ''} "
                     f"| {versus['new_wording']['folds_lower_than_compared'] if versus else ''} "
                     f"| {score['near_matches']['log_loss']:.3f} | {score['all_activities']['log_loss']:.3f} "
                     f"| {difference_with_interval(versus['all_activities']) if versus else ''} "
                     f"| {score['new_wording']['auc']:.3f} | {score['new_wording']['calibration_error']:.3f} |")
    groups = summary["new_wording_by_history"]
    lines += ["", "**Difference from the very basic baseline on new wording, by the learner's number of earlier "
              "answers** (paired by answer, 95% learner-bootstrap interval; first row: the baseline's log loss)", "",
              "| Model | " + " | ".join(f"{label.replace('-', '–')} ({item['answers']:,} answers)"
                                     for label, item in groups.items()) + " |",
              "| --- |" + " ---: |" * len(groups),
              f"| {NAMES['very_basic_baselines']} | "
              + " | ".join(f"{item['reference_log_loss']:.3f}" for item in groups.values()) + " |"]
    lines += [f"| {NAMES[name]} | " + " | ".join(difference_with_interval(item["differences"][name])
                                                 for item in groups.values()) + " |"
              for name in names if name != "very_basic_baselines"]
    lines += ["", "**Settings chosen in each outer fold** (only the settings the model reads: DKT's text settings are "
              "the logistic's of the same fold)", "",
              "| Model | " + " | ".join(f"Fold {fold}" for fold in FOLDS) + " |", "| --- |" + " --- |" * len(FOLDS)]
    for name, chosen in summary["chosen_settings"].items():
        lines.append(f"| {NAMES[name]} | " + " | ".join(setting_text(name, chosen[outer_name(fold)]) for fold in FOLDS)
                     + " |")
    if summary["models_not_completed"]:
        lines += ["", "**Not completed:** " + ", ".join(NAMES[name] for name in summary["models_not_completed"]) + "."]
    lines += ["", f"**Best literature baseline** (lowest log loss on new wording): "
              f"{NAMES[summary['best_literature_baseline']]}."]
    return "\n".join(lines) + "\n"


def draw_against_baseline(summary, target):
    """Each model minus the very basic baseline on the three panels, with 95% intervals."""
    names = [name for name in summary["models_completed"] if name in summary["against_the_very_basic_baseline"]]
    height = 0.35 * len(names) + 2.0  # inches
    fig, axes = plt.subplots(1, 3, figsize=(13, height), sharey=True)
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
        ax.set_title(f"{title} (very basic baseline: {baseline:.3f})", fontsize=10)
        ax.set_xlabel("← lower: better      model minus baseline      higher: worse →", fontsize=8)
    difference_legend(fig, "lower (better)", "higher (worse)")
    fig.suptitle("Each model against the very basic baseline on the 5 outer folds (log loss, paired by answer, "
                 "95% intervals)", fontsize=11)
    fig.tight_layout(rect=(0, 0.6 / height, 1, 1))
    fig.savefig(target, dpi=150)
    plt.close(fig)


# For the tuning curves: the setting that makes each model more or less flexible, and whether its grid
# is on a log scale.
CURVE_SETTINGS = {"rasch": ("C", True), "afm": ("C", True), "pfa": ("C", True), "logistic": ("C", True),
                  "dkt": ("epochs", False), "language_model": ("context_tokens", True)}
CURVE_TOP = 0.03  # the curves are cut above this distance from the fold's lowest loss


def draw_tuning_curves(searches, target):
    """Along one setting of each model: at each value, the lowest inner loss among the settings
    evaluated with it, minus the fold's lowest; one line per outer fold, the chosen value circled."""
    names = [name for name in CURVE_SETTINGS if name in searches]
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 2.8), squeeze=False)
    for ax, name in zip(axes.flat, names):
        setting, log_scale = CURVE_SETTINGS[name]
        for fold, item in searches[name].items():
            lowest = min(loss for _, loss in item["inner_losses"])
            values = sorted({candidate[setting] for candidate, _ in item["inner_losses"]})
            profile = [min(loss for candidate, loss in item["inner_losses"] if candidate[setting] == value) - lowest
                       for value in values]
            line, = ax.plot(values, np.minimum(profile, CURVE_TOP), marker=".", linewidth=1,
                            label=fold.replace("outer_fold_", "fold "))
            chosen = item["chosen"][setting]
            ax.plot(chosen, min(profile[values.index(chosen)], CURVE_TOP), "o", markerfacecolor="none",
                    color=line.get_color(), markersize=8)
        if log_scale:
            ax.set_xscale("log")
        ax.set_ylim(-0.001, CURVE_TOP * 1.05)
        ax.set_title(NAMES[name], fontsize=9)
        ax.set_xlabel(setting.replace("_", " "), fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    axes.flat[0].set_ylabel("Inner log loss minus\nthe fold's lowest", fontsize=8)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Tuning curves: log loss on the new-wording answers of the 4 inner splits (circle: the value chosen; "
                 f"cut at {CURVE_TOP})", fontsize=10)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)


def summarize(rows):
    """Every number of step 5 from the saved forecasts: models.json, its tables and figures."""
    names = completed_models(rows)
    forecasts = merged_forecasts({name: FORECASTS / f"{name}.csv.gz" for name in names}, rows)
    outer = with_descriptions(forecasts[forecasts["split"].isin([outer_name(fold) for fold in FOLDS])], rows,
                              dataset.exercise_texts())
    searches = {search_name(name): read_search(SEARCHES / f"{search_name(name)}.json")
                for name in names}
    outer_scores = score_all(outer, names)
    literature = [name for name in LITERATURE_BASELINES if name in names]
    summary = {
        "models_completed": names,
        "models_not_completed": [name for name in REPORT_MODEL_ORDER if name not in names],
        "chosen_settings": {name: {fold: setting_for_json(item["chosen"]) for fold, item in search.items()}
                            for name, search in searches.items()},
        "settings_evaluated_per_fold": {name: float(np.mean([item["settings_evaluated"] for item in search.values()]))
                                        for name, search in searches.items()},
        "inner_log_loss_on_new_wording": inner_log_losses(forecasts, names),
        "outer_scores": outer_scores,
        "against_the_very_basic_baseline": {name: compare(outer, name, "very_basic_baselines")
                                            for name in names if name != "very_basic_baselines"},
        "new_wording_by_history": gain_by_group(outer, names, "history_group"),
        "best_literature_baseline": min(literature, key=lambda name: outer_scores[name]["new_wording"]["log_loss"]),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "models_tables.md").write_text(tables(summary), encoding="utf-8")
    draw_against_baseline(summary, OUTPUT / "models_against_baseline.png")
    draw_tuning_curves(searches, OUTPUT / "tuning_curves.png")
    (OUTPUT / "models.json").write_text(json.dumps(rounded(summary), indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: round(outer_scores[name]["new_wording"]["log_loss"], 4) for name in names}, indent=1))


def main(names):
    rows = dataset.development_rows()
    blocks = InputBlocks(rows, dataset.exercise_texts())
    missing = [name for name in REPORT_MODELS_TUNED_HERE if not (FORECASTS / f"{name}.csv.gz").exists()
               or (name == "dkt" and not (FORECASTS / "dkt_three_seeds.csv.gz").exists())]
    if LANGUAGE_MODEL_SETTINGS.exists() and not (FORECASTS / "language_model.csv.gz").exists():
        missing.append("language_model")
    for name in names or missing:
        tune_model(name, rows, blocks)
    if not names:
        summarize(rows)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    main(sys.argv[1:])
