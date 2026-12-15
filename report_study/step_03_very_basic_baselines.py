"""Step 3: the very basic baselines of protocol section 5, on the 25 development splits.

For each outer fold, the baseline with the lowest log loss on new wording over its 4 inner splits
is chosen (ties within 0.0005 go to the simpler one). It is the starting point of section 8.
Writes the forecasts to data/forecasts/ and, in results/report_study/step_03_very_basic_baselines/:
baseline_scores.json (every number), baseline_tables.md (the tables of report_study/RESULTS.md) and
baseline_scores.png."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis_settings import BASELINE_HISTORY_BINS, BASELINE_HISTORY_LABELS, BASELINES  # noqa: E402
from forecasting import paths  # noqa: E402
from forecasting.data import dataset  # noqa: E402
from forecasting.data.splits import FOLDS, development_splits, inner_name, outer_name  # noqa: E402
from forecasting.evaluation.reporting import (LOWER_COLOR, PANELS, difference_color,  # noqa: E402
                                              difference_legend, difference_with_interval, draw_difference,
                                              new_wording_log_losses, panels, rounded, three_decimals)
from forecasting.evaluation.scores import answer_log_loss, paired_difference, scores  # noqa: E402
from forecasting.models.tuning import first_lowest  # noqa: E402
from forecasting.models.very_basic_baselines import forecast, history_successes  # noqa: E402

OUTPUT = paths.REPORT_STUDY_RESULTS / "step_03_very_basic_baselines"
FORECASTS = paths.REPORT_STUDY_FORECASTS / "step_03_very_basic_baselines.csv.gz"
NAMES = {"base_rate": "Base rate", "format_rate": "Format rate", "learner_rate": "Learner rate",
         "exercise_rate": "Exercise rate"}


def all_forecasts(rows):
    """One row per split and scored activity, with the forecast of every baseline and the wording flag."""
    successes = history_successes(rows)
    parts = []
    for name, fitting, scored in development_splits(rows):
        part = forecast(rows, fitting, scored, successes)
        part.insert(0, "split", name)
        part.insert(1, "activity_id", rows.loc[scored, "activity_id"].to_numpy())
        parts.append(part)
    forecasts = pd.concat(parts, ignore_index=True)
    return dataset.with_new_wording(forecasts)


def choose_baseline(inner):
    """The baseline with the lowest log loss on new wording; near ties go to the simpler."""
    losses = new_wording_log_losses(inner, BASELINES)
    return first_lowest(list(BASELINES), list(losses.values())), losses


def by_earlier_answers(outer):
    """Log loss of the learner rate and the base rate by number of earlier answers (all activities)."""
    bins = pd.cut(outer["earlier_answers"], BASELINE_HISTORY_BINS, labels=BASELINE_HISTORY_LABELS)
    return {label: {"answers": len(part),
                    **{name: float(answer_log_loss(part["correct"], part[name]).mean())
                       for name in ("base_rate", "learner_rate")}}
            for label, part in outer.groupby(bins, observed=True)}


def tables(summary):
    """The tables of report_study/RESULTS.md, one per panel, from the unrounded numbers."""
    lines = []
    for panel, title in PANELS.items():
        answers = summary["outer_scores"]["base_rate"][panel]["answers"]
        lines += [f"**{title}** ({answers:,} answers)", "",
                  "| Baseline | Log loss | Difference from the base rate (95% interval) | AUC | RMSE | Accuracy |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for name in BASELINES:
            score = summary["outer_scores"][name][panel]
            difference = ""
            if name != "base_rate":
                difference = difference_with_interval(summary["difference_from_base_rate"][name][panel])
            lines.append(f"| {NAMES[name]} | {score['log_loss']:.3f} | {difference} | {score['auc']:.3f} "
                         f"| {score['rmse']:.3f} | {score['accuracy']:.3f} |")
        lines.append("")
    return "\n".join(lines)


CHOSEN_COLOR = "#1F5FA8"


def draw_baseline_scores(summary, chosen, target):
    """Difference in log loss from the base rate, with 95% intervals. Blue: the chosen baseline;
    the others coloured as in every such figure (green lower, red higher, grey not distinguishable)."""
    others = [name for name in BASELINES if name != "base_rate"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
    for ax, panel in zip(axes, PANELS):
        low = min(summary["difference_from_base_rate"][name][panel]["interval_95"][0] for name in others)
        left, right = low * 1.2, -low * 0.35
        ax.axvspan(left, 0, color=LOWER_COLOR, alpha=0.06)
        for i, name in enumerate(others):
            item = summary["difference_from_base_rate"][name][panel]
            color = CHOSEN_COLOR if name in chosen else difference_color(item)
            draw_difference(ax, i, item, color, capsize=4, markersize=8)
            ax.annotate(three_decimals(item["difference"]), (item["difference"], i), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=8, color=color)
        ax.axvline(0, color="black", linewidth=1)
        ax.set_xlim(left, right)
        ax.set_ylim(len(others) - 0.5, -0.6)
        ax.set_yticks(range(len(others)), [NAMES[name] for name in others])
        ax.set_xlabel("← better      log loss minus base rate      worse →", fontsize=9)
        ax.set_title(f"{PANELS[panel]} ({summary['outer_scores']['base_rate'][panel]['answers']:,} answers)",
                     fontsize=10)
    difference_legend(fig, "better than base rate", "worse than base rate",
                      [(CHOSEN_COLOR, "chosen (start of step 6)")])
    fig.suptitle("Very basic baselines against the base rate (95% intervals)", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(target, dpi=150)
    plt.close(fig)


def main():
    rows = dataset.development_rows()
    forecasts = all_forecasts(rows)
    paths.REPORT_STUDY_FORECASTS.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(FORECASTS, index=False, compression=paths.REPEATABLE_GZIP)

    facts = rows.set_index("activity_id")[["correct", "learner_id", "earlier_answers"]]
    forecasts = forecasts.join(facts, on="activity_id")
    outer = forecasts[forecasts["split"].isin([outer_name(fold) for fold in FOLDS])]

    chosen = {}
    for fold in FOLDS:
        inner = forecasts[forecasts["split"].isin([inner_name(fold, other) for other in FOLDS if other != fold])]
        name, losses = choose_baseline(inner)
        chosen[outer_name(fold)] = {"chosen": name, "inner_log_loss_on_new_wording": losses}

    def difference(part, first, second):
        """Log loss of `first` minus `second` on the same answers, with its learner-bootstrap interval."""
        return paired_difference(part["correct"], part[first], part[second], part["learner_id"])

    summary = {
        "outer_scores": {name: {panel: scores(part["correct"], part[name], part["learner_id"], part["split"])
                                for panel, part in panels(outer).items()} for name in BASELINES},
        "difference_from_base_rate": {name: {panel: difference(part, name, "base_rate")
                                             for panel, part in panels(outer).items()}
                                      for name in BASELINES if name != "base_rate"},
        "exercise_rate_minus_format_rate": {panel: difference(part, "exercise_rate", "format_rate")
                                            for panel, part in panels(outer).items()},
        "log_loss_by_earlier_answers": by_earlier_answers(outer),
        "chosen_on_inner_splits": chosen,
    }
    text = tables(summary)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "baseline_tables.md").write_text(text, encoding="utf-8")
    draw_baseline_scores(summary, {item["chosen"] for item in chosen.values()}, OUTPUT / "baseline_scores.png")
    summary = rounded(summary)  # tables and figures read the unrounded numbers, the JSON file these
    (OUTPUT / "baseline_scores.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {panel: summary["outer_scores"][name][panel]["log_loss"] for panel in PANELS}
                      for name in BASELINES}, indent=2))
    print(json.dumps({fold: item["chosen"] for fold, item in chosen.items()}))


if __name__ == "__main__":
    main()
