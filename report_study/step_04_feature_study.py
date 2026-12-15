"""Step 4: the feature study of protocol section 6, on the 5 outer splits of development.

A descriptive study, not a choice: one logistic regression with the starting settings of the
logistic family (section 7), the same C for every input set, and no tuning.
- ladder: the input sets of section 4, each paired with the one before;
- each block alone, paired with the base rate;
- alternatives: each one replaces its block in the full set H+S+T+R+L;
- the first input sets against the very basic baselines they extend;
- block R added to H+S+T on new wording, apart for the stems a fitting row also has;
- the ladder again, with each input set's C chosen on the 4 inner splits of each outer fold;
- each block left out of the full set, and S+T against S;
- text and other learners added, by exercise format and by exercise kind, on new wording;
- associations: Spearman correlation of every numeric feature with full credit, on the scored
  rows of each outer fold (the 5 folds hold different learners);
- correlations between the numeric features of the blocks H, S, R and L, on the same rows;
- the share of full credit by group of values of the strongest feature of each block, on the same rows.
Needs the text vectors (report_study/compute_text_vectors.py). Writes the forecasts to
data/forecasts/ and, in results/report_study/step_04_feature_study/: feature_study.json (every number),
feature_study_tables.md (the tables of report_study/RESULTS.md) and one figure per question:
feature_ladder.png (each block added, and each block left out), feature_blocks_alone.png (what each
block knows alone), feature_alternatives.png (another version of one block), feature_ladder_chosen_penalty.png
(the ladder with a chosen penalty), associations.png, strongest_features.png and feature_correlations.png."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis_settings import GRIDS, INPUT_SETS, LOGISTIC_SEARCH_START  # noqa: E402
from forecasting import paths  # noqa: E402
from forecasting.data import dataset  # noqa: E402
from forecasting.data.splits import FOLDS, inner_splits, outer_split  # noqa: E402
from forecasting.evaluation.reporting import (LOWER_COLOR, PANELS, compare, difference,  # noqa: E402
                                              difference_color, difference_legend, difference_with_interval,
                                              draw_difference, full_credit_intervals, rounded, score_all,
                                              three_decimals)
from forecasting.evaluation.scores import answer_log_loss  # noqa: E402
from forecasting.features.structure import (RELEASE_CATEGORIES, RELEASE_NUMBERS, exercise_kind,  # noqa: E402
                                            extended_structure)
from forecasting.features.history import extended_history  # noqa: E402
from forecasting.features.input_blocks import InputBlocks, input_set_name  # noqa: E402
from forecasting.features.other_learners import learner_levels, same_wording_prior  # noqa: E402
from forecasting.features.preprocessing import category_inputs, numeric_inputs  # noqa: E402
from forecasting.models.logistic_regression import logistic_forecast  # noqa: E402
from forecasting.models.tuning import first_lowest  # noqa: E402
from forecasting.models.very_basic_baselines import forecast as baseline_forecast, history_successes  # noqa: E402

OUTPUT = paths.REPORT_STUDY_RESULTS / "step_04_feature_study"
FORECASTS = paths.REPORT_STUDY_FORECASTS / "step_04_feature_study.csv.gz"
LADDER = [input_set_name(input_set) for input_set in INPUT_SETS]
FULL_INPUT_SET = LADDER[-1]
BLOCKS_ALONE = ["S", "T", "R", "L"]
# Each alternative: (name, block it replaces in the full set, its own block). R always uses E5 stems.
ALTERNATIVES = [
    ("H: extended history (21 features)", "H", "H_extended"),
    ("S: extended structure (18 quantities)", "S", "S_extended"),
    ("T: TF-IDF instead of E5", "T", "T_tfidf"),
    ("T: Azure instead of E5", "T", "T_azure"),
    ("T: frozen Qwen instead of E5", "T", "T_frozen_qwen"),
    ("T: whole exercise instead of three fields", "T", "T_whole_exercise"),
    ("T: stem instead of three fields", "T", "T_stem"),
    ("R: same-wording prior instead of neighbours", "R", "R_same_wording"),
    ("R: level-matched neighbours", "R", "R_level_matched"),
]
# Every block is fitted with the starting settings of the logistic family (text, neighbours, C);
# a text alternative changes only its encoder or its fields.
START = LOGISTIC_SEARCH_START
TEXT_ALTERNATIVES = {"T_tfidf": {"text_encoder": "tfidf"}, "T_azure": {"text_encoder": "azure"},
                     "T_frozen_qwen": {"text_encoder": "frozen_qwen"},
                     "T_whole_exercise": {"text_fields": "whole_exercise"}, "T_stem": {"text_fields": "stem"}}
AGAINST_BASELINES = [("H", "learner_rate"), ("H+S", "format_rate")]
SHOWN_ASSOCIATIONS = 15
STRONG_CORRELATION = 0.7  # the pairs of features listed in the tables
CORRELATED_BLOCKS = ("H", "S", "R", "L")
C_GRID = GRIDS["logistic"]["C"]  # ascending: the first C is the strongest penalty
LEFT_OUT = ["H", "S", "T", "R", "L"]
LEFT_OUT_GROUP = f"Each block left out of {FULL_INPUT_SET}, and S+T vs S"
# The figures draw S+T vs S apart from the blocks left out, as its own group.
TEXT_ADDED_TO_S = "S+T vs S"
# The figures of comparisons, one question each: file name -> (title, groups of comparisons).
COMPARISON_FIGURES = {
    "feature_ladder.png": ("What each block of inputs changes (95% intervals)", ("Ladder", LEFT_OUT_GROUP)),
    "feature_blocks_alone.png": ("What each block knows on its own (95% intervals)",
                                 ("Each block alone, vs the base rate", "Against the very basic baselines",
                                  TEXT_ADDED_TO_S)),
    "feature_alternatives.png": ("Does another version of one block do better? (95% intervals)",
                                 (f"Alternatives, each replacing its block in {FULL_INPUT_SET}",)),
    "feature_ladder_chosen_penalty.png": ("The ladder again, with each set's penalty chosen on the inner splits "
                                          "(95% intervals)", ("Ladder with each set's C chosen on the inner splits",)),
}
# The feature most associated with full credit in each of these blocks is drawn with its share of
# full credit by group of values (one strong feature per block: those of a block repeat each other);
# a feature with at most FEATURE_GROUPS distinct values gets one group per value, any other one per decile.
STRONGEST_FEATURE_BLOCKS = ("H", "S", "R", "L")
FEATURE_GROUPS = 10
# What the value of a drawn feature means, for its axis (a feature not listed is labelled "value").
FEATURE_VALUES = {
    "H: success_rate_same_format": "learner's earlier full-credit share in this format, smoothed, minus 0.5\n"
                                   "(0 when the learner has no earlier answer in this format)",
    "S: options_present": "the exercise shows options to choose from (1) or not (0)",
    "R: neighbour_success_rate": "full-credit share of the fitting answers to the most similar stems, smoothed",
    "L: max_word_overlap_with_text_screens": "highest word overlap of the exercise with a lesson text screen "
                                             "the learner played",
}
BY_FORMAT = [("H+S+T", "H+S"), ("H+S+T+R", "H+S+T")]
# The figures: short group headings (the tables keep the long ones); a row is "+B to X" (block B
# added to input set X) or "A vs B", with the difference X+B minus X, or A minus B.
FIGURE_GROUPS = {"Ladder": "Each block added to the ones before",
                 "Each block alone, vs the base rate": "Each block alone",
                 f"Alternatives, each replacing its block in {FULL_INPUT_SET}":
                     f"One block changed, the other four as in {FULL_INPUT_SET}",
                 "Against the very basic baselines": "Against the very basic baselines",
                 "Ladder with each set's C chosen on the inner splits":
                     "Ladder, each set with its C chosen on the inner splits",
                 LEFT_OUT_GROUP: "Each block added last to the other four",
                 TEXT_ADDED_TO_S: "Block T added to S alone"}
FIGURE_ALTERNATIVES = {"H: extended history (21 features)": "H extended (21 features) vs H",
                       "S: extended structure (18 quantities)": "S extended (18 quantities) vs S",
                       "T: TF-IDF instead of E5": "T with TF-IDF vs T with E5",
                       "T: Azure instead of E5": "T with Azure vs T with E5",
                       "T: frozen Qwen instead of E5": "T with frozen Qwen vs T with E5",
                       "T: whole exercise instead of three fields": "T of the whole exercise vs T of three fields",
                       "T: stem instead of three fields": "T of the stem vs T of three fields",
                       "R: same-wording prior instead of neighbours": "R same-wording prior vs R neighbours",
                       "R: level-matched neighbours": "R level-matched vs R neighbours"}
BLOCK_COLORS = {"H": "#1F5FA8", "S": "#E08214", "R": "#2E7D32", "L": "#7B3294"}
BLOCK_NAMES = {"H": "H: history", "S": "S: structure", "R": "R: other learners", "L": "L: lessons"}


def extended_tables(rows, texts):
    """The two alternatives that need no fitting: the extended history and the extended structure."""
    release = rows[list(RELEASE_NUMBERS)].astype(float).reset_index(drop=True)
    return {"H": extended_history(rows, texts), "S": pd.concat([release, extended_structure(rows, texts)], axis=1)}


def block_inputs(blocks, extended, split, levels):
    """The five blocks and every alternative as input matrices, fitted on the split's fitting rows."""
    _, fitting, _ = split
    rows = blocks.rows
    inputs = {letter: blocks.block(letter, split, START) for letter in LEFT_OUT}
    inputs["H_extended"] = numeric_inputs(extended["H"], fitting)
    inputs["S_extended"] = np.hstack([category_inputs(rows[list(RELEASE_CATEGORIES)], fitting),
                                      numeric_inputs(extended["S"], fitting)])
    for name, change in TEXT_ALTERNATIVES.items():
        inputs[name] = blocks.block("T", split, {**START, **change})
    inputs["R_level_matched"] = numeric_inputs(blocks.neighbour_table(fitting, START, levels), fitting)
    inputs["R_same_wording"] = numeric_inputs(
        same_wording_prior(rows["exercise_id"].to_numpy(), blocks.learners, blocks.correct, fitting), fitting)
    return inputs


def chosen_c(blocks, outer):
    """For each set of the ladder, the C with the lowest log loss on the new-wording answers of the
    outer fold's 4 inner splits pooled; ties go to the smaller C (the stronger penalty)."""
    rows, correct = blocks.rows, blocks.correct
    summed = {name: np.zeros(len(C_GRID)) for name in LADDER}
    answers = 0
    for split in inner_splits(rows, outer):
        name, fitting, scored = split
        new = scored & dataset.new_wording_rows(name, rows["activity_id"])
        answers += new.sum()
        for input_set in LADDER:
            inputs = np.hstack([blocks.block(letter, split, START) for letter in input_set.split("+")])
            for i, c in enumerate(C_GRID):
                forecast = logistic_forecast(inputs, correct, fitting, new, c)
                summed[input_set][i] += answer_log_loss(correct[new], forecast).sum()
    return {input_set: first_lowest(C_GRID, total / answers) for input_set, total in summed.items()}


def input_sets():
    """Every fitted model of the study: name -> blocks."""
    sets = {name: name.split("+") for name in LADDER + BLOCKS_ALONE + ["S+T"]}
    for block in LEFT_OUT:
        sets[f"{FULL_INPUT_SET} without {block}"] = [member for member in FULL_INPUT_SET.split("+") if member != block]
    for label, replaced, alternative in ALTERNATIVES:
        sets[label] = [alternative if block == replaced else block for block in FULL_INPUT_SET.split("+")]
    return sets


def correlations(features, correct, scored):
    """Spearman correlation of every feature with full credit on the scored rows (0 for a constant)."""
    result = {}
    for block, frame in features.items():
        for column in frame:
            values = frame.loc[scored, column]
            constant = values.nunique() < 2
            result[f"{block}: {column}"] = 0.0 if constant else float(
                spearmanr(values, correct[scored], nan_policy="omit").statistic)
    return result


def feature_correlations(tables, scored):
    """Spearman correlation between the numeric features of the blocks H, S, R and L on the scored
    rows (pairwise complete; a feature constant on these rows has none)."""
    frame = pd.concat([tables[block].reset_index(drop=True).add_prefix(f"{block}: ") for block in CORRELATED_BLOCKS],
                      axis=1)
    return frame.loc[scored].corr(method="spearman")


def mean_correlations(per_fold):
    """The mean of the folds' correlation matrices, and the pairs at or above STRONG_CORRELATION."""
    names = list(per_fold[0].columns)
    mean = pd.concat(per_fold).groupby(level=0, sort=False).mean().loc[names, names]
    pairs = [{"features": [first, second], "mean_rho": float(mean.loc[first, second])}
             for i, first in enumerate(names) for second in names[i + 1:]
             if abs(mean.loc[first, second]) >= STRONG_CORRELATION]
    return {"features": names, "mean_rho": [[None if np.isnan(value) else float(value) for value in row]
                                            for row in mean.to_numpy()],
            "strongly_correlated_pairs": sorted(pairs, key=lambda pair: -abs(pair["mean_rho"]))}


def associations(per_fold, features):
    """Mean, range and sign stability over the folds, and the share of rows with a value (block R,
    fitted per split, is never missing); strongest first."""
    result = {}
    for name in per_fold[0]:
        block, column = name.split(": ")
        rho = np.array([fold[name] for fold in per_fold])
        result[name] = {"mean_rho": float(rho.mean()), "min_rho": float(rho.min()), "max_rho": float(rho.max()),
                        "same_sign_in_all_folds": bool(rho.mean() != 0 and (np.sign(rho) == np.sign(rho.mean())).all()),
                        "share_of_rows_with_value": float(features[block][column].notna().mean())
                        if block in features else 1.0}
    return dict(sorted(result.items(), key=lambda item: -abs(item[1]["mean_rho"])))


def shares_by_feature_group(values, scored_rows, associations_found):
    """For the feature most associated with full credit in each block of STRONGEST_FEATURE_BLOCKS, the
    share of full credit in each group of values, with its 95% learner-bootstrap interval. Every
    development row is counted once, on the outer fold that scores it."""
    names = [next(name for name in associations_found if name.split(":")[0] == block)
             for block in STRONGEST_FEATURE_BLOCKS]
    result = {}
    for name in names:
        rows = scored_rows.assign(value=values[name].to_numpy()).dropna(subset=["value"])
        if rows["value"].nunique() <= FEATURE_GROUPS:
            rows["group"] = rows["value"].rank(method="dense").astype(int)
        else:
            rows["group"] = pd.qcut(rows["value"], FEATURE_GROUPS, labels=False, duplicates="drop")
        intervals = full_credit_intervals(rows, "group")
        result[name] = [{"median_value": float(part["value"].median()), "answers": len(part),
                         "full_credit_share": float(part["correct"].mean()), "interval_95": intervals[str(group)]}
                        for group, part in rows.groupby("group")]
    return result


def other_learners_by_stem(forecasts):
    """Block R added to H+S+T on new wording, apart for the rows whose stem a fitting row also has."""
    new = forecasts[forecasts["new_wording"]]
    return {label: difference(new[new["stem_in_fitting_rows"] == seen], "H+S+T+R", "H+S+T")
            for label, seen in (("stem also in the fitting rows", True), ("stem not in the fitting rows", False))}


def by_group(forecasts, column):
    """On new wording, each pair of BY_FORMAT within each value of a column (format or exercise kind)."""
    new = forecasts[forecasts["new_wording"]]
    return {f"{first} vs {second}": {value: difference(part, first, second) for value, part in new.groupby(column)}
            for first, second in BY_FORMAT}


def comparisons(summary):
    """Every paired comparison of the study, by group: (label in the figure and tables, item)."""
    def versus(group):
        """Label each comparison of a group by the blocks it compares."""
        return [(f"{name.split(' vs ')[0]} (vs {item['compared_with'].replace('_', ' ')})", item)
                for name, item in group.items()]
    return {
        "Ladder": versus(summary["ladder"]),
        "Each block alone, vs the base rate": [(f"{name} alone", item)
                                               for name, item in summary["each_block_alone"].items()],
        f"Alternatives, each replacing its block in {FULL_INPUT_SET}": list(summary["alternatives"].items()),
        "Against the very basic baselines": versus(summary["against_baselines"]),
        "Ladder with each set's C chosen on the inner splits": versus(summary["ladder_with_chosen_c"]),
        LEFT_OUT_GROUP: versus(summary["each_block_left_out"]),
    }


def tables(summary):
    """The tables of report_study/RESULTS.md, from the unrounded numbers."""
    lines = ["**Differences in log loss, paired by answer** (95% learner-bootstrap interval; "
             "folds: in how many of the 5 outer folds the first model is lower)", ""]
    for group, items in comparisons(summary).items():
        lines += [f"*{group}*", "",
                  "| Comparison | New wording | Folds | Near matches | All activities | Folds |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for label, item in items:
            new, near, every = item["new_wording"], item["near_matches"], item["all_activities"]
            lines.append(f"| {label} | {difference_with_interval(new)} | {new['folds_lower_than_compared']} "
                         f"| {difference_with_interval(near)} | {difference_with_interval(every)} "
                         f"| {every['folds_lower_than_compared']} |")
        lines.append("")
    lines += ["*Block R added to H+S+T, on new wording, by whether a fitting row has the same stem*", "",
              "| New-wording answers | Answers | Difference | Folds |", "| --- | ---: | ---: | ---: |"]
    for label, item in summary["other_learners_by_stem"].items():
        lines.append(f"| {label} | {item['answers']:,} | {difference_with_interval(item)} "
                     f"| {item['folds_lower_than_compared']} |")
    lines.append("")
    lines += ["*C chosen on the inner splits, by outer fold* (grid from "
              f"{C_GRID[0]:g} to {C_GRID[-1]:g})", "",
              "| Input set | " + " | ".join(f"Fold {fold}" for fold in FOLDS) + " |",
              "| --- |" + " ---: |" * len(FOLDS)]
    for name, values in summary["chosen_c"].items():
        lines.append(f"| {name} | " + " | ".join(f"{c:g}" for c in values) + " |")
    for key, title, heading in (("by_format", "exercise format", "Format"),
                                ("by_exercise_kind", "exercise kind", "Exercise kind")):
        lines += ["", f"*Text and other learners added, on new wording, by {title}*", "",
                  f"| {heading} | Answers | "
                  + " | ".join(f"{first} vs {second} | Folds" for first, second in BY_FORMAT) + " |",
                  "| --- | ---: |" + " ---: | ---: |" * len(BY_FORMAT)]
        groups = summary[key]
        for value in groups[f"{BY_FORMAT[0][0]} vs {BY_FORMAT[0][1]}"]:
            items = [groups[f"{first} vs {second}"][value] for first, second in BY_FORMAT]
            lines.append(f"| {value.replace('_', ' ')} | {items[0]['answers']:,} | "
                         + " | ".join(f"{difference_with_interval(item)} | {item['folds_lower_than_compared']}"
                                      for item in items) + " |")
    lines.append("")
    lines += ["**Scores of every model** (5 outer folds pooled; AUC: mean over the folds)", "",
              "| Model | Log loss, new wording | Log loss, near matches | Log loss, all | AUC, new wording "
              "| AUC, all | Calibration error, new wording | RMSE, new wording | RMSE, all | Accuracy, new wording "
              "| Accuracy, all |",
              "| --- |" + " ---: |" * 10]
    for name, score in summary["outer_scores"].items():
        new, near, every = score["new_wording"], score["near_matches"], score["all_activities"]
        lines.append(f"| {name.replace('_', ' ')} | {new['log_loss']:.3f} | {near['log_loss']:.3f} "
                     f"| {every['log_loss']:.3f} | {new['auc']:.3f} | {every['auc']:.3f} "
                     f"| {new['calibration_error']:.3f} | {new['rmse']:.3f} | {every['rmse']:.3f} "
                     f"| {new['accuracy']:.3f} | {every['accuracy']:.3f} |")
    lines += ["", f"**The {SHOWN_ASSOCIATIONS} numeric features most associated with full credit** (Spearman ρ on "
              "the scored rows of each outer fold, mean of the 5 folds; rows without a value left out)", "",
              "| Feature | Mean ρ | Range over folds | Same sign in all folds | Rows with a value |",
              "| --- | ---: | ---: | :---: | ---: |"]
    for name, item in list(summary["associations"].items())[:SHOWN_ASSOCIATIONS]:
        lines.append(f"| {name} | {three_decimals(item['mean_rho'])} "
                     f"| {three_decimals(item['min_rho'])} to {three_decimals(item['max_rho'])} "
                     f"| {'yes' if item['same_sign_in_all_folds'] else 'no'} "
                     f"| {item['share_of_rows_with_value']:.0%} |")
    pairs = summary["correlations_between_features"]["strongly_correlated_pairs"]
    lines += ["", f"**Pairs of numeric features with |ρ| ≥ {STRONG_CORRELATION}** (blocks H, S, R and L; Spearman ρ "
              "on the scored rows of each outer fold, mean of the 5 folds; every pair in feature_correlations.png)", "",
              "| Feature | Feature | Mean ρ |", "| --- | --- | ---: |"]
    lines += [f"| {pair['features'][0]} | {pair['features'][1]} | {three_decimals(pair['mean_rho'])} |"
              for pair in pairs]
    return "\n".join(lines) + "\n"


def figure_row(label, item):
    """A row of the figures: "+B to X" when the first model is input set X with block B added,
    "A vs B" otherwise. "Full set without B (vs full set)" is drawn the other way round, as B added
    to the other four, so that in every row left of 0 means a lower log loss with the addition or
    with the first model."""
    if " without " in label:
        block = label.split(" without ")[1].split(" ")[0]
        rest = "+".join(member for member in FULL_INPUT_SET.split("+") if member != block)
        flipped = {panel: {"difference": -value["difference"],
                           "interval_95": [-value["interval_95"][1], -value["interval_95"][0]]}
                   for panel, value in item.items() if panel in PANELS}
        return f"+{block} to {rest}", flipped
    if label in FIGURE_ALTERNATIVES:
        return FIGURE_ALTERNATIVES[label], item
    if label.endswith(" alone"):
        return f"{label.split(' ')[0]} vs base rate", item
    first, second = label.replace(", C chosen", "").rstrip(")").split(" (vs ")
    if first.split("+")[:-1] == second.split("+"):
        return f"+{first.split('+')[-1]} to {second}", item
    return f"{first} vs {second}", item


def draw_comparisons(groups, target, heading, numbers):
    """Differences in log loss with 95% intervals, by group, on the three panels; green: lower,
    red: higher, grey: not distinguishable; with `numbers`, the difference above each point."""
    labels, rows, headings = [], [], []
    for group, items in groups.items():
        headings.append(len(labels))
        labels.append(FIGURE_GROUPS[group])
        rows.append(None)
        for label, item in items:
            label, item = figure_row(label, item)
            labels.append(label)
            rows.append(item)
    height = 0.3 * len(labels) + 1.8  # inches
    fig, axes = plt.subplots(1, 3, figsize=(14, height), sharey=True)
    for ax, (panel, title) in zip(axes, PANELS.items()):
        for i, item in enumerate(rows):
            if item is None:
                continue
            color = difference_color(item[panel])
            draw_difference(ax, i, item[panel], color, capsize=3, markersize=6)
            if numbers:
                ax.annotate(three_decimals(item[panel]["difference"]), (item[panel]["difference"], i),
                            xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7, color=color)
        left, right = ax.get_xlim()
        ax.axvspan(left, 0, color=LOWER_COLOR, alpha=0.06)
        ax.set_xlim(left, right)
        for i in headings[1:]:
            ax.axhline(i - 0.5, color="#BDBDBD", linewidth=0.8)
        ax.axvline(0, color="black", linewidth=1)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))  # few ticks, so that their labels never overlap
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.set_ylim(len(labels) - 0.5, -0.6)
        ax.set_title(title, fontsize=10)
    for i in headings:
        axes[0].get_yticklabels()[i].set_fontweight("bold")
    fig.text(0.5, 0.3 / height, "Difference in log loss, paired by answer: \"+B to X\" is X+B minus X, "
             "\"A vs B\" is A minus B\n← lower: the addition or A is better      higher: it is worse →",
             ha="center", va="bottom", fontsize=9)
    difference_legend(fig, "lower (better)", "higher (worse)")
    fig.suptitle(heading, fontsize=11)
    fig.tight_layout(rect=(0, 0.75 / height, 1, 1 - 0.15 / height))
    fig.savefig(target, dpi=150)
    plt.close(fig)


def association_label(name, item):
    """The feature's name, with the share of rows that have a value when some have none."""
    label = name.split(": ")[1].replace("_", " ")
    share = item["share_of_rows_with_value"]
    return label if share == 1 else f"{label} ({share:.0%} of rows)"


def draw_associations(summary, target):
    """The features most associated with full credit, from the most positive to the most negative,
    coloured by block (hollow: only in an extended alternative)."""
    items = sorted(list(summary["associations"].items())[:SHOWN_ASSOCIATIONS], key=lambda pair: -pair[1]["mean_rho"])
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(items) + 1.6))
    for i, (name, item) in enumerate(items):
        block = name.split(":")[0]
        color = BLOCK_COLORS[block.split(" ")[0]]
        ax.plot([item["min_rho"], item["max_rho"]], [i, i], color=color, alpha=0.4, linewidth=4,
                solid_capstyle="butt")
        ax.plot(item["mean_rho"], i, "o", color=color, markersize=7,
                markerfacecolor="white" if "extended" in block else color)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks(range(len(items)), [association_label(name, item) for name, item in items], fontsize=9)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlabel("Spearman ρ with full credit\n← the higher the value, the less often right      the more often right →", fontsize=9)
    shown = sorted({name.split(":")[0].split(" ")[0] for name, _ in items}, key=list(BLOCK_COLORS).index)
    blocks = [plt.Line2D([], [], marker="o", color=BLOCK_COLORS[block], linestyle="", label=BLOCK_NAMES[block])
              for block in shown]
    reading = [plt.Line2D([], [], marker="o", color="grey", markerfacecolor="white", linestyle="",
                          label="only in an extended alternative"),
               plt.Line2D([], [], marker="o", color="grey", linestyle="", label="mean of the 5 folds"),
               plt.Line2D([], [], color="grey", alpha=0.4, linewidth=4, label="lowest to highest fold")]
    ax.legend(handles=blocks + reading, fontsize=8, loc="upper left")
    ax.set_title(f"The {len(items)} features most associated with full credit", fontsize=11)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)


def draw_feature_shares(summary, target):
    """One small panel per feature: the share of full credit in each group of its values (the dot is at
    the group's median value), with 95% learner-bootstrap intervals; dashed: all answers."""
    items = summary["full_credit_by_feature_group"]
    overall = summary["full_credit_share_of_scored_rows"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharey=True)
    for ax, (name, groups) in zip(axes.ravel(), items.items()):
        x = np.array([group["median_value"] for group in groups])
        y = np.array([group["full_credit_share"] for group in groups])
        error = np.abs(np.array([group["interval_95"] for group in groups]).T - y)
        color = BLOCK_COLORS[name.split(":")[0]]
        ax.errorbar(x, y, yerr=error, marker="o", capsize=3, color=color)
        ax.axhline(overall, color="grey", linestyle="--", linewidth=1)
        association = summary["associations"][name]
        ax.set_xlabel(f"{FEATURE_VALUES.get(name, 'value')}\n(dot at the median of each group)", fontsize=8)
        ax.set_title(f"{BLOCK_NAMES[name.split(':')[0]]}: {association_label(name, association)}\n"
                     f"ρ = {three_decimals(association['mean_rho'])}", fontsize=9)
        ax.set_ylim(0, 1)
    for ax in axes[:, 0]:
        ax.set_ylabel("Share with full credit (95% interval)")
    fig.suptitle("The strongest feature of each block: the share of full credit by group of values\n"
                 f"(deciles, or one group per value when a feature has at most {FEATURE_GROUPS}; "
                 "dashed: all answers)", fontsize=11)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)


def draw_feature_correlations(summary, target):
    """The mean correlation between every two numeric features, by block (blank: no value)."""
    item = summary["correlations_between_features"]
    names = item["features"]
    values = np.array([[np.nan if value is None else value for value in row] for row in item["mean_rho"]])
    fig, ax = plt.subplots(figsize=(11, 9.5))
    image = ax.imshow(values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), [name.split(": ")[1].replace("_", " ") for name in names], rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), [name.split(": ")[1].replace("_", " ") for name in names], fontsize=7)
    blocks = [name.split(":")[0] for name in names]
    for block in CORRELATED_BLOCKS:
        first, last = blocks.index(block), len(blocks) - 1 - blocks[::-1].index(block)
        for edge in (first - 0.5, last + 0.5):
            ax.axhline(edge, color="black", linewidth=0.8)
            ax.axvline(edge, color="black", linewidth=0.8)
    for tick, block in zip(ax.get_yticklabels(), blocks):
        tick.set_color(BLOCK_COLORS[block])
    for tick, block in zip(ax.get_xticklabels(), blocks):
        tick.set_color(BLOCK_COLORS[block])
    fig.colorbar(image, ax=ax, shrink=0.6, label="Spearman ρ, mean of the 5 outer folds")
    ax.set_title("Correlation between the numeric features of the blocks H, S, R and L\n(labels coloured by block: "
                 + ", ".join(BLOCK_NAMES[block] for block in CORRELATED_BLOCKS) + ")", fontsize=11)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)


def draw_figures(summary):
    groups = comparisons(summary)
    left_out = groups[LEFT_OUT_GROUP]
    groups[LEFT_OUT_GROUP] = [row for row in left_out if not row[0].startswith("S+T ")]
    groups[TEXT_ADDED_TO_S] = [row for row in left_out if row[0].startswith("S+T ")]
    for name, (heading, shown) in COMPARISON_FIGURES.items():
        draw_comparisons({group: groups[group] for group in shown}, OUTPUT / name, heading, numbers=True)
    draw_associations(summary, OUTPUT / "associations.png")
    draw_feature_shares(summary, OUTPUT / "strongest_features.png")
    draw_feature_correlations(summary, OUTPUT / "feature_correlations.png")


def main():
    rows = dataset.development_rows()
    texts = dataset.exercise_texts()
    correct = rows["correct"].to_numpy(dtype=float)
    successes = history_successes(rows)
    blocks = InputBlocks(rows, texts)
    extended = extended_tables(rows, texts)
    stem_texts = np.array([texts[activity]["stem"].strip().lower() for activity in rows["activity_id"]])
    levels = learner_levels(successes, rows["earlier_answers"].to_numpy())
    sets = input_sets()
    # The numeric features, labelled by block; "extended" marks those only in an alternative.
    unfitted = blocks.unfitted
    features = {"H": unfitted["H"], "H extended": extended["H"].drop(columns=unfitted["H"].columns),
                "S": unfitted["S"], "S extended": extended["S"].drop(columns=unfitted["S"].columns),
                "L": unfitted["L"]}

    parts, per_fold, between, chosen = [], [], [], {name: [] for name in LADDER}
    # The value of every feature on the rows each outer fold scores, for the shares by group of values.
    scored_values, scored_rows = [], []
    main_features = {block: unfitted[block] for block in ("H", "S", "L")}
    for fold in FOLDS:
        split = outer_split(rows, fold)
        name, fitting, scored = split
        inputs = block_inputs(blocks, extended, split, levels)
        neighbours = blocks.neighbour_table(fitting, START)
        per_fold.append(correlations({**features, "R": neighbours}, correct, scored))
        between.append(feature_correlations({**main_features, "R": neighbours}, scored))
        scored_values.append(pd.concat([frame.loc[scored].reset_index(drop=True).add_prefix(f"{block}: ")
                                        for block, frame in {**main_features, "R": neighbours}.items()], axis=1))
        scored_rows.append(rows.loc[scored, ["learner_id", "correct"]].reset_index(drop=True))
        part = rows.loc[scored, ["activity_id", "learner_id", "correct"]].assign(split=name)
        part["stem_in_fitting_rows"] = np.isin(stem_texts[scored], stem_texts[fitting])
        part["exercise_format"] = rows.loc[scored, "exercise_format"]
        baselines = baseline_forecast(rows, fitting, scored, successes)
        for baseline in ("base_rate", "learner_rate", "format_rate"):
            part[baseline] = baselines[baseline]
        for model, members in sets.items():
            part[model] = logistic_forecast(np.hstack([inputs[block] for block in members]), correct, fitting,
                                            scored, START["C"])
        for model, c in chosen_c(blocks, fold).items():
            chosen[model].append(c)
            part[f"{model}, C chosen"] = logistic_forecast(np.hstack([inputs[block] for block in model.split("+")]),
                                                           correct, fitting, scored, c)
        parts.append(part)
        print(f"{name} done", flush=True)
    forecasts = pd.concat(parts, ignore_index=True)
    forecasts = dataset.with_new_wording(forecasts)
    paths.REPORT_STUDY_FORECASTS.mkdir(parents=True, exist_ok=True)
    forecasts.drop(columns=["learner_id", "correct"]).to_csv(FORECASTS, index=False,
                                                             compression=paths.REPEATABLE_GZIP)

    kinds = {key: exercise_kind(exercise_format, texts[key])
             for key, exercise_format in zip(rows["activity_id"], rows["exercise_format"])}
    forecasts["exercise_kind"] = forecasts["activity_id"].map(kinds)
    tuned = [f"{name}, C chosen" for name in LADDER]
    left_out = [f"{FULL_INPUT_SET} without {block}" for block in LEFT_OUT]
    summary = {
        "settings": {**{key: value for key, value in LOGISTIC_SEARCH_START.items() if key != "input_set"},
                     "full_input_set": FULL_INPUT_SET,
                     "splits": "the 5 outer splits of development; C fixed except in the ladder with a chosen penalty"},
        "input_sets": sets,
        "outer_scores": score_all(forecasts, ["base_rate", "learner_rate", "format_rate", *sets, *tuned]),
        "ladder": {name: compare(forecasts, name, previous) for name, previous in zip(LADDER, ["base_rate", *LADDER])},
        "each_block_alone": {name: compare(forecasts, name, "base_rate") for name in BLOCKS_ALONE},
        "alternatives": {label: compare(forecasts, label, FULL_INPUT_SET) for label, _, _ in ALTERNATIVES},
        "against_baselines": {f"{name} vs {baseline}": compare(forecasts, name, baseline)
                              for name, baseline in AGAINST_BASELINES},
        "other_learners_by_stem": other_learners_by_stem(forecasts),
        "chosen_c": chosen,
        "ladder_with_chosen_c": {name: compare(forecasts, name, previous)
                                 for name, previous in zip(tuned, ["base_rate", *tuned])},
        "each_block_left_out": {**{name: compare(forecasts, name, FULL_INPUT_SET) for name in left_out},
                                "S+T": compare(forecasts, "S+T", "S")},
        "by_format": by_group(forecasts, "exercise_format"),
        "by_exercise_kind": by_group(forecasts, "exercise_kind"),
        "associations": associations(per_fold, features),
        "correlations_between_features": mean_correlations(between),
    }
    scored_rows = pd.concat(scored_rows, ignore_index=True)
    summary["full_credit_share_of_scored_rows"] = float(scored_rows["correct"].mean())
    summary["full_credit_by_feature_group"] = shares_by_feature_group(
        pd.concat(scored_values, ignore_index=True), scored_rows, summary["associations"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "feature_study_tables.md").write_text(tables(summary), encoding="utf-8")
    draw_figures(summary)
    summary = rounded(summary)  # tables and figures read the unrounded numbers, the JSON file these
    (OUTPUT / "feature_study.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    print(json.dumps({name: summary["outer_scores"][name]["new_wording"]["log_loss"]
                      for name in summary["outer_scores"]}, indent=2))


if __name__ == "__main__":
    main()
