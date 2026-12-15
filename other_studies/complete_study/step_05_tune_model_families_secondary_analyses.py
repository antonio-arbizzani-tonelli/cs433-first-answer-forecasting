"""Step 5, secondary analyses: they choose nothing (protocol section 7, what step 5 reports).

In each outer fold, the setting step 5 chose is fitted again on the outer split:
- with the seed of step 5 and two more, for the families whose fit depends on a seed (MLP, matrix
  factorization, the sequence models), with the convergence of every fit (MLP and matrix factorization: before the
  iteration limit; sequence models: the training loss of each epoch);
- the logistic family without block T, where its chosen input set has it;
- matrix factorization and the hierarchical model with the logistic family's starting text
  representation in place of the one the logistic family chose.
Each variant is compared, paired by answer, with the family's own outer forecasts of step 5. The
time of every fit is recorded.

Usage: python other_studies/complete_study/step_05_tune_model_families_secondary_analyses.py (after step 5)
Writes results/other_studies/complete_study/step_05_tune_model_families/secondary_analyses.json (every number) and
secondary_analyses_tables.md."""

import json
from pathlib import Path
import sys
import time
import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis_settings import LOGISTIC_SEARCH_START, MORE_SEEDS, SEED, SEQUENCE_FAMILIES  # noqa: E402
from forecasting import paths  # noqa: E402
from forecasting.data import dataset  # noqa: E402
from forecasting.data.splits import FOLDS, outer_name, outer_split  # noqa: E402
from forecasting.evaluation.reporting import compare, difference_with_interval, rounded, score_all  # noqa: E402
from forecasting.features.input_blocks import InputBlocks  # noqa: E402
from other_studies.complete_study.model_families import NAMES, make_family, merged_forecasts, read_search  # noqa: E402

STEP_5 = paths.COMPLETE_STUDY_RESULTS / "step_05_tune_model_families"
STEP_5_FORECASTS = paths.COMPLETE_STUDY_FORECASTS / "step_05_tune_model_families"
SEEDED_FAMILIES = ("mlp", "matrix_factorization", *SEQUENCE_FAMILIES)
TEXT_SETTINGS = ("text_encoder", "text_fields", "components_per_field")


def chosen_settings(name):
    """{outer fold number: the setting step 5 chose there}."""
    search = read_search(STEP_5 / "search" / f"{name}.json")
    return {fold: search[outer_name(fold)]["chosen"] for fold in FOLDS}


def refit(name, rows, blocks, change=lambda setting: setting, seed=SEED):
    """The outer forecasts of the family's chosen settings, changed by `change`, with this seed; the
    time of each fit and what each fit records about its convergence."""
    family = make_family(name, rows, blocks, seed)
    parts, seconds = [], {}
    for fold, setting in chosen_settings(name).items():
        split = outer_split(rows, fold)
        start = time.time()
        forecast = family.forecast(split, change(setting))
        seconds[outer_name(fold)] = time.time() - start
        parts.append(pd.DataFrame({"split": split[0], "activity_id": rows.loc[split[2], "activity_id"].to_numpy(),
                                   "variant": forecast}))
    fits = {"seconds": seconds}
    if hasattr(family, "converged"):
        fits["converged"] = family.converged
    if hasattr(family, "training_losses"):
        fits["training_loss_by_epoch"] = list(family.training_losses.values())
    return pd.concat(parts, ignore_index=True), fits


def against_step_5(name, variant, rows):
    """The variant against the family's outer forecasts of step 5, with the scores of both."""
    forecasts = merged_forecasts({name: STEP_5_FORECASTS / f"{name}.csv.gz"}, rows)
    forecasts = forecasts.merge(variant, on=["split", "activity_id"], validate="one_to_one")
    return {"scores": score_all(forecasts, [name, "variant"]),
            "variant_minus_step_5": compare(forecasts, "variant", name)}


def without_text(setting):
    return {**setting, "input_set": tuple(block for block in setting["input_set"] if block != "text")}


def with_starting_text(setting):
    return {**setting, **{key: LOGISTIC_SEARCH_START[key] for key in TEXT_SETTINGS if key in setting}}


def tables(summary):
    """The tables of the secondary analyses, from the unrounded numbers."""
    lines = ["**Variants against each family's own outer forecasts of step 5** (difference: variant minus step 5, "
             "log loss, paired by answer, with a 95% learner-bootstrap interval)", "",
             "| Family | Variant | Log loss, new wording | Difference, new wording | Difference, all |",
             "| --- | --- | ---: | ---: | ---: |"]
    for name, variants in summary["variants"].items():
        for label, item in variants.items():
            versus = item["variant_minus_step_5"]
            lines.append(f"| {NAMES[name]} | {label.replace('_', ' ')} "
                         f"| {item['scores']['variant']['new_wording']['log_loss']:.3f} "
                         f"| {difference_with_interval(versus['new_wording'])} "
                         f"| {difference_with_interval(versus['all_activities'])} |")
    lines += ["", "**Convergence** (fits that stopped before their iteration limit, of all fits made here)", "",
              "| Family | Converged |", "| --- | ---: |"]
    for name, variants in summary["variants"].items():
        flags = [flag for item in variants.values() for flag in item["fits"].get("converged", [])]
        if flags:
            lines.append(f"| {NAMES[name]} | {sum(flags)} of {len(flags)} |")
    lines += ["", "**Seconds per fit on the outer split** (mean of the fits made here)", "",
              "| Family | Seconds |", "| --- | ---: |"]
    for name, variants in summary["variants"].items():
        seconds = [s for item in variants.values() for s in item["fits"]["seconds"].values()]
        lines.append(f"| {NAMES[name]} | {sum(seconds) / len(seconds):.0f} |")
    return "\n".join(lines) + "\n"


def main():
    rows = dataset.development_rows()
    blocks = InputBlocks(rows, dataset.exercise_texts())
    plan = [(name, f"seed_{seed}", lambda setting: setting, seed) for name in SEEDED_FAMILIES
            for seed in (SEED, *MORE_SEEDS)]
    plan += [("logistic", "without_block_T", without_text, SEED)]
    plan += [(name, "starting_text_representation", with_starting_text, SEED)
             for name in ("matrix_factorization", "hierarchical")]
    variants = {}
    for name, label, change, seed in plan:
        variant, fits = refit(name, rows, blocks, change, seed)
        variants.setdefault(name, {})[label] = {**against_step_5(name, variant, rows), "fits": fits}
        print(f"{name} {label}: {variants[name][label]['scores']['variant']['new_wording']['log_loss']:.4f}",
              flush=True)
    summary = {"variants": variants}
    (STEP_5 / "secondary_analyses_tables.md").write_text(tables(summary), encoding="utf-8")
    (STEP_5 / "secondary_analyses.json").write_text(json.dumps(rounded(summary), indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=ConvergenceWarning)  # recorded in the summary instead
    main()
