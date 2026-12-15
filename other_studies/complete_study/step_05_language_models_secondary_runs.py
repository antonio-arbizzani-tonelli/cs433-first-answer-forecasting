"""Step 5, secondary: the language models' secondary runs on Kuma; they choose nothing (protocol section 7).

Reads the outer forecasts imported by other_studies/complete_study/language_models/kuma/import_from_kuma.py and,
where they are there, the main runs of step 5 (forecasts and controls) and the logistic family. A
kind of a run is analysed only when it covers the 5 outer splits. Every difference is paired by
answer, in log loss, with a 95% learner-bootstrap interval:
- the same recipe on Kuma against the main run (how reproducible a fit is);
- each longer context against 512 tokens, on every panel and, on new wording, by the learner's
  number of earlier answers (the groups of step 5);
- trained against shuffled texts at 4,096 tokens (the text, once the history is in the prompt);
- three seeds at 512 tokens: the spread of the log loss, and each seed against the logistic family;
- every trained run against the logistic family;
- the log loss on the fitting rows against the outer rows (over- or underfitting);
- the time and GPU memory of every fit.

Usage: python other_studies/complete_study/step_05_language_models_secondary_runs.py
Writes results/other_studies/complete_study/step_05_tune_model_families/language_models/secondary_runs.json (every number),
secondary_runs_tables.md and secondary_runs_context.png."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_settings import LANGUAGE_MODEL_SECONDARY_RUNS, LANGUAGE_MODELS, SEED  # noqa: E402
from forecasting import paths  # noqa: E402
from forecasting.data import dataset  # noqa: E402
from forecasting.data.splits import FOLDS, outer_name  # noqa: E402
from forecasting.evaluation.reporting import (compare, difference, difference_color, difference_legend,  # noqa: E402
                                              draw_difference,
                                              difference_with_interval, rounded, score_all, three_decimals)
from forecasting.evaluation.scores import answer_log_loss  # noqa: E402
from other_studies.complete_study.model_families import NAMES  # noqa: E402
from step_05_tune_model_families import EARLIER_ANSWER_BINS, EARLIER_ANSWER_LABELS  # noqa: E402

OUTPUT = paths.COMPLETE_STUDY_RESULTS / "step_05_tune_model_families" / "language_models"
SECONDARY = paths.COMPLETE_STUDY_FORECASTS / "step_05_language_model_secondary_runs"
STEP_5 = paths.COMPLETE_STUDY_FORECASTS / "step_05_tune_model_families"
CONTROLS = paths.COMPLETE_STUDY_FORECASTS / "step_05_language_model_controls"
OUTER_SPLITS = {outer_name(fold) for fold in FOLDS}
REFERENCE = "context_512"
SEED_RUNS = {SEED: REFERENCE, **{plan["seed"]: run for run, plan in LANGUAGE_MODEL_SECONDARY_RUNS.items()
                                 if run.startswith("seed_")}}
CONTEXT_RUNS = {plan["context_tokens"]: run for run, plan in LANGUAGE_MODEL_SECONDARY_RUNS.items()
                if run.startswith("context_")}


def complete(table, column):
    """The column covers every scored row of the 5 outer splits."""
    return column in table and table[column].notna().all() and set(table["split"]) == OUTER_SPLITS


def outer_forecasts(model, rows):
    """One row per outer split and scored activity; one column per complete forecast of this model:
    '<run>/<kind>' for the secondary runs, 'main/<kind>' for the main run, and 'logistic'."""
    columns = {}
    for run in LANGUAGE_MODEL_SECONDARY_RUNS:
        path = SECONDARY / run / f"{model}.csv.gz"
        if path.exists():
            table = pd.read_csv(path)
            columns.update({f"{run}/{kind}": table[["split", "activity_id", kind]].rename(columns={kind: "forecast"})
                            for kind in LANGUAGE_MODEL_SECONDARY_RUNS[run]["kinds"] if complete(table, kind)})
    sources = {"main/trained": (STEP_5 / f"{model}.csv.gz", "forecast"), "logistic": (STEP_5 / "logistic.csv.gz", "forecast"),
               "main/shuffled_texts": (CONTROLS / f"{model}.csv.gz", "shuffled_texts"),
               "main/zero_shot": (CONTROLS / f"{model}.csv.gz", "zero_shot")}
    for name, (path, column) in sources.items():
        if path.exists():
            table = pd.read_csv(path)
            table = table[table["split"].isin(OUTER_SPLITS)]
            if complete(table, column):
                columns[name] = table[["split", "activity_id", column]].rename(columns={column: "forecast"})
    merged = None
    for name, table in columns.items():
        table = table.rename(columns={"forecast": name})
        merged = table if merged is None else merged.merge(table, on=["split", "activity_id"], validate="one_to_one")
    if merged is None:
        return None
    merged = dataset.with_new_wording(merged)
    return merged.merge(rows[["activity_id", "learner_id", "correct", "earlier_answers"]], on="activity_id",
                        validate="many_to_one")


def by_earlier_answers(forecasts, first, second):
    """On new wording, in each group of earlier answers: first minus second."""
    new = forecasts[forecasts["new_wording"]]
    groups = new.groupby(pd.cut(new["earlier_answers"], EARLIER_ANSWER_BINS, labels=EARLIER_ANSWER_LABELS),
                         observed=True)
    return {str(label): difference(part, first, second) for label, part in groups}


def fitting_row_gaps(model, rows):
    """For each trained run: log loss on its own fitting rows and on the outer rows (all activities)."""
    result = {}
    for run in LANGUAGE_MODEL_SECONDARY_RUNS:
        fitting_path, outer_path = SECONDARY / run / f"{model}_fitting_rows.csv.gz", SECONDARY / run / f"{model}.csv.gz"
        if not (fitting_path.exists() and outer_path.exists()):
            continue
        fitting, outer = pd.read_csv(fitting_path), pd.read_csv(outer_path)
        if not (complete(fitting, "forecast") and complete(outer, "trained")):
            continue
        outcomes = rows.set_index("activity_id")["correct"]
        result[run] = {"fitting_rows": float(answer_log_loss(fitting["activity_id"].map(outcomes), fitting["forecast"]).mean()),
                       "outer_rows": float(answer_log_loss(outer["activity_id"].map(outcomes), outer["trained"]).mean())}
        result[run]["outer_minus_fitting"] = result[run]["outer_rows"] - result[run]["fitting_rows"]
    return result


def analyse(model, rows):
    forecasts = outer_forecasts(model, rows)
    if forecasts is None:
        return None
    names = [column for column in forecasts if "/" in column or column == "logistic"]
    available = set(names)
    result = {"scores": score_all(forecasts, names)}
    if f"{REFERENCE}/trained" in available and "main/trained" in available:
        kuma, main = forecasts[f"{REFERENCE}/trained"], forecasts["main/trained"]
        result["kuma_against_main_run"] = {**compare(forecasts, f"{REFERENCE}/trained", "main/trained"),
                                           "mean_absolute_forecast_difference": float((kuma - main).abs().mean()),
                                           "largest_forecast_difference": float((kuma - main).abs().max())}
    result["context_against_512"] = {
        str(context): {kind: {**compare(forecasts, f"{run}/{kind}", f"{REFERENCE}/{kind}"),
                              "new_wording_by_earlier_answers": by_earlier_answers(forecasts, f"{run}/{kind}",
                                                                                   f"{REFERENCE}/{kind}")}
                       for kind in ("trained", "zero_shot") if f"{run}/{kind}" in available and f"{REFERENCE}/{kind}" in available}
        for context, run in CONTEXT_RUNS.items() if run != REFERENCE}
    result["trained_against_shuffled_texts"] = {
        source: compare(forecasts, f"{source}/trained", f"{source}/shuffled_texts")
        for source in ("main", *LANGUAGE_MODEL_SECONDARY_RUNS) if f"{source}/trained" in available and f"{source}/shuffled_texts" in available}
    seeds = {seed: f"{run}/trained" for seed, run in SEED_RUNS.items() if f"{run}/trained" in available}
    if len(seeds) > 1:
        losses = {seed: result["scores"][name]["new_wording"]["log_loss"] for seed, name in seeds.items()}
        result["seeds"] = {"new_wording_log_loss": {str(seed): loss for seed, loss in losses.items()},
                           "standard_deviation": float(np.std(list(losses.values()), ddof=1)),
                           "range": float(max(losses.values()) - min(losses.values()))}
    if "logistic" in available:
        result["against_logistic"] = {name: compare(forecasts, name, "logistic") for name in names
                                      if name.endswith("/trained")}
    result["fitting_rows_against_outer_rows"] = fitting_row_gaps(model, rows)
    return result


def costs(log):
    """For each run and model: mean seconds per kind, largest GPU memory, micro-batches used, GPUs."""
    model_names = {settings["model"]: name for name, settings in LANGUAGE_MODELS.items()}
    result = {}
    for item in log["tasks"].values():
        entry = result.setdefault((item["run"], model_names[item["model"]]), {
            "seconds": {}, "peak_gpu_memory_gb": 0.0, "micro_batches": set(), "gpus": set()})
        for kind, numbers in item["kinds"].items():
            entry["seconds"].setdefault(kind, []).append(numbers["seconds"])
            entry["peak_gpu_memory_gb"] = max(entry["peak_gpu_memory_gb"], numbers["peak_gpu_memory_gb"])
            if numbers["micro_batch"]:
                entry["micro_batches"].add(numbers["micro_batch"])
        entry["gpus"].add(item["gpu"])
    for entry in result.values():
        entry["seconds"] = {kind: float(np.mean(values)) for kind, values in entry["seconds"].items()}
        entry["micro_batches"], entry["gpus"] = sorted(entry["micro_batches"]), sorted(entry["gpus"])
    return {run: {model: result[run, model] for model in LANGUAGE_MODELS if (run, model) in result}
            for run in LANGUAGE_MODEL_SECONDARY_RUNS if any(key[0] == run for key in result)}


def section(title, header, rows, text_columns=2):
    """A titled table, or nothing when it has no rows (a run that is not back yet); the first
    `text_columns` columns are aligned left, the numbers right."""
    columns = header.count("|") - 1
    alignment = "|" + " --- |" * text_columns + " ---: |" * (columns - text_columns)
    return [title, "", header, alignment, *rows, ""] if rows else []


def tables(summary):
    models = summary["models"].items()
    rows = []
    for model, item in models:
        runs = dict.fromkeys(name.split("/")[0] for name in item["scores"] if "/" in name)
        for run in runs:
            cells = [f"{item['scores'][f'{run}/{kind}']['new_wording']['log_loss']:.3f} / "
                     f"{item['scores'][f'{run}/{kind}']['all_activities']['log_loss']:.3f}"
                     if f"{run}/{kind}" in item["scores"] else "" for kind in ("trained", "zero_shot", "shuffled_texts")]
            rows.append(f"| {NAMES[model]} | {run.replace('_', ' ')} | " + " | ".join(cells) + " |")
    lines = ["The main run of each language model (trained, and its two controls) and, once they are back, its "
             "secondary runs; a table appears when it has rows.", ""]
    lines += section("**Log loss on the outer splits** (new wording / all activities)",
                    "| Model | Run | Trained | Zero-shot | Shuffled texts |", rows)
    rows = []
    for model, item in models:
        pairs = []
        if "kuma_against_main_run" in item:
            pairs.append(("512 tokens on Kuma minus main run", item["kuma_against_main_run"]))
        for context, kinds in item["context_against_512"].items():
            pairs += [(f"{kind.replace('_', '-')}: {context} minus 512 tokens", versus) for kind, versus in kinds.items()]
        pairs += [(f"trained minus shuffled texts ({source.replace('_', ' ')})", versus)
                  for source, versus in item["trained_against_shuffled_texts"].items()]
        pairs += [(f"{name.split('/')[0].replace('_', ' ')} minus logistic", versus)
                  for name, versus in item.get("against_logistic", {}).items()]
        rows += [f"| {NAMES[model]} | {label} | {difference_with_interval(versus['new_wording'])} "
                 f"| {difference_with_interval(versus['all_activities'])} |" for label, versus in pairs]
    lines += section("**Paired differences** (log loss, first minus second, 95% learner-bootstrap interval)",
                     "| Model | Comparison | New wording | All activities |", rows)
    rows = []
    for model, item in models:
        for context, kinds in item["context_against_512"].items():
            if "trained" in kinds:
                groups = kinds["trained"]["new_wording_by_earlier_answers"]
                rows.append(f"| {NAMES[model]} | {context} | " + " | ".join(
                    difference_with_interval(groups[label]) if label in groups else "" for label in EARLIER_ANSWER_LABELS) + " |")
    lines += section("**Longer context against 512 tokens, trained, on new wording, by the learner's number of earlier "
                     "answers**", "| Model | Context | " + " | ".join(EARLIER_ANSWER_LABELS) + " |", rows)
    rows = []
    for model, item in models:
        if "seeds" in item:
            losses = item["seeds"]["new_wording_log_loss"]
            rows.append(f"| {NAMES[model]} | " + " | ".join(f"{losses[str(seed)]:.3f}" if str(seed) in losses else ""
                                                          for seed in SEED_RUNS)
                        + f" | {item['seeds']['standard_deviation']:.4f} | {item['seeds']['range']:.4f} |")
    lines += section("**Seeds at 512 tokens** (new-wording log loss of each seed; standard deviation and range)",
                     "| Model | " + " | ".join(str(seed) for seed in SEED_RUNS) + " | Standard deviation | Range |", rows,
                     text_columns=1)
    rows = [f"| {NAMES[model]} | {run.replace('_', ' ')} | {gap['fitting_rows']:.3f} | {gap['outer_rows']:.3f} "
            f"| {three_decimals(gap['outer_minus_fitting'])} |"
            for model, item in models for run, gap in item["fitting_rows_against_outer_rows"].items()]
    lines += section("**Fitting rows against outer rows** (trained, log loss, all activities)",
                     "| Model | Run | Fitting rows | Outer rows | Outer minus fitting |", rows)
    rows = []
    for run, run_models in summary["costs"].items():
        for model, entry in run_models.items():
            minutes = [f"{entry['seconds'][kind] / 60:.1f}" if kind in entry["seconds"] else ""
                       for kind in ("trained", "zero_shot", "shuffled_texts")]
            rows.append(f"| {run.replace('_', ' ')} | {NAMES[model]} | " + " | ".join(minutes)
                        + f" | {entry['peak_gpu_memory_gb']:.1f} | {', '.join(map(str, entry['micro_batches']))} "
                        f"| {', '.join(entry['gpus'])} |")
    lines += section("**Cost** (mean minutes per outer split, largest GPU memory)",
                     "| Run | Model | Trained | Zero-shot | Shuffled texts | GPU memory (GB) | Micro-batch | GPU |", rows)
    return "\n".join(lines)


def draw_context(summary, path):
    """Per model: each longer context minus 512 tokens, trained, new wording, by earlier answers."""
    panels = [(model, item["context_against_512"]) for model, item in summary["models"].items()
              if any("trained" in kinds for kinds in item["context_against_512"].values())]
    if not panels:
        return
    sizes = [sum("trained" in kinds for kinds in contexts.values()) * len(EARLIER_ANSWER_LABELS) for _, contexts in panels]
    fig, axes = plt.subplots(len(panels), 1, figsize=(6.5, 0.22 * sum(sizes) + 1.2 * len(panels) + 0.6),
                             gridspec_kw={"height_ratios": sizes}, sharex=True, squeeze=False)
    for ax, (model, contexts) in zip(axes[:, 0], panels):
        labels, position = [], 0
        for label in EARLIER_ANSWER_LABELS:
            for context, kinds in contexts.items():
                item = kinds.get("trained", {}).get("new_wording_by_earlier_answers", {}).get(label)
                if item:
                    draw_difference(ax, position, item, difference_color(item))
                    labels.append((position, f"{label} earlier, {int(context):,} tokens"))
                    position += 1
            position += 0.6
        ax.set_yticks([p for p, _ in labels], [text for _, text in labels], fontsize=7)
        ax.invert_yaxis()
        ax.axvline(0, color="#444444", linewidth=0.8)
        ax.set_title(f"{NAMES[model]}: longer context minus 512 tokens", fontsize=9)
    left, right = axes[0, 0].get_xlim()
    for ax in axes[:, 0]:
        ax.axvspan(min(left, -0.001), 0, color="#E8F5E9", zorder=0)
    axes[0, 0].set_xlim(min(left, -0.001), right)
    axes[-1, 0].set_xlabel("← better   log loss difference, new wording   worse →")
    difference_legend(fig, "better than 512 tokens", "worse than 512 tokens")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    rows = dataset.development_rows()
    log_path = OUTPUT / "secondary_runs_log.json"
    summary = {"models": {model: item for model in LANGUAGE_MODELS if (item := analyse(model, rows)) is not None},
               "costs": costs(json.loads(log_path.read_text())) if log_path.exists() else {}}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "secondary_runs_tables.md").write_text(tables(summary), encoding="utf-8")
    (OUTPUT / "secondary_runs.json").write_text(json.dumps(rounded(summary), indent=1) + "\n", encoding="utf-8")
    draw_context(summary, OUTPUT / "secondary_runs_context.png")
    print("written:", OUTPUT / "secondary_runs_tables.md")


if __name__ == "__main__":
    main()
