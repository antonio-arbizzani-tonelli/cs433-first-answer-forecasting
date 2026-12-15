"""Step 2: describe the development data.

Only development rows are described; for the test, only its size (outcomes stay unread).
Writes, in results/report_study/step_02_explore_data/:
- data_description.json: every number of this step;
- variable_catalogue.md: every field of the table, what it means, its values and how the study uses it;
- data_overview.png: full credit by format, by earlier answers, by learner, and on new wording;
- distributions.png: how activities spread over learners and exercises, and how long the texts are;
- full_credit_by_group.png: full credit by account class and language, and partial credit by format;
- exercise_kinds_and_text.png: full credit by exercise kind, and by thirds of text length and option
  similarity within each format (protocol of the report study, section 6);
- new_wording_similarity.png: how far each scored exercise text is from every text seen before."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis_settings import BOOTSTRAP_DRAWS, NEW_WORDING_MAX_SIMILARITY, NUMBER_OF_FOLDS, SEED  # noqa: E402
from forecasting import paths  # noqa: E402
from forecasting.data import dataset  # noqa: E402
from forecasting.data.new_wording import WordingIndex  # noqa: E402
from forecasting.data.splits import FOLDS, outer_name, outer_split  # noqa: E402
from forecasting.evaluation.reporting import full_credit_intervals  # noqa: E402
from forecasting.features.structure import (RELEASE_CATEGORIES, RELEASE_NUMBERS, exercise_kind,  # noqa: E402
                                            extended_structure)

OUTPUT = paths.REPORT_STUDY_RESULTS / "step_02_explore_data"
CATEGORICAL = ("exercise_format", "language", "lesson_class", "topic_category", "account_class")
FLAGS = ("subsection_order_is_special", "is_remedial", "added_after_start", "from_bank", "premade",
         "lesson_missing", "language_missing", "subsection_position_missing")
EARLIER_ANSWER_BINS = [-1, 0, 1, 2, 4, 9, 19, 49, np.inf]
EARLIER_ANSWER_LABELS = ["0", "1", "2", "3-4", "5-9", "10-19", "20-49", "50+"]
QUANTILES = (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)
# Thresholds near NEW_WORDING_MAX_SIMILARITY, to show how much the new-wording share depends on it.
NEARBY_THRESHOLDS = (0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.99)
FIGURE_THRESHOLDS = (0.85, 0.93, 0.99)  # the ones written in the similarity figure
FREQUENT_LEARNER_ACTIVITIES = 5  # learners with at least this many activities, for the spread of their shares
# Panel (b) again on the same learners in every group: those with at least this many activities, over
# their first this many answers.
SAME_LEARNERS_ACTIVITIES = 20
# How often the same exercise text is shown in development, in groups of activities.
EXERCISE_REPEAT_BINS = [0, 1, 4, 19, np.inf]
EXERCISE_REPEAT_LABELS = ["once", "2-4 times", "5-19 times", "20 times or more"]
# A group with fewer answers gets no bar in full_credit_by_group.png: its share would be mostly noise.
MIN_ANSWERS_DRAWN = 30
# Partial credit: the share of an answer's parts that are right (blanks, items, pairs, positions).
PARTIAL_CREDIT_LABELS = {"no_part_right": "no part right", "some_parts_right": "some parts right",
                         "full_credit": "full credit"}
PARTIAL_CREDIT_COLORS = {"no_part_right": "#C44E52", "some_parts_right": "#CCB974", "full_credit": "#55A868"}
# Text difficulty within a format: each measure, its label, and the formats where it is defined
# (None: every format). The answers of a format are split in TEXT_GROUPS groups of equal size.
TEXT_MEASURES = {"words": ("number of words of the displayed exercise", None),
                 "option_overlap": ("highest word overlap between two options",
                                    ("multiple_choice", "fill_in_the_blank"))}
TEXT_GROUPS = 3
TEXT_GROUP_COLORS = ("#9ECAE1", "#4292C6", "#08519C")  # lowest to highest third

# The variable catalogue: what each field of the table means, and how the study uses it.
FIELD_MEANINGS = {
    "correct": ("Full credit on the learner's first answer (1) or not (0)", "the outcome every forecast predicts"),
    "share_of_parts_correct": ("Share of the answer's parts that are right (partial credit)",
                               "never a target; the extended history of step 4 reads it for earlier answers"),
    "learner_id": ("Anonymous learner", "groups and folds; the learner bootstrap resamples it"),
    "exercise_id": ("The displayed exercise (format and text)", "near matches, the exercise rate, block R"),
    "exercise_format": ("Multiple choice, fill in the blank, categorization, matching, sequencing, open answer",
                        "block S"),
    "language": ("Language of the lesson", "block S"),
    "lesson_class": ("Kind of lesson in Scholé's release (public catalogue, research study, sample, generated)",
                     "block S"),
    "topic_category": ("Topic of the lesson's template", "block S"),
    "account_class": ("Kind of account (public, organisation, education, research participant)",
                      "not an input; a group of the error analysis and of the fairness checks"),
    "section_order": ("Position of the section in the lesson", "block S"),
    "subsection_position": ("Position of the subsection in the lesson, as text (1.1, 1.2, ...)",
                            "not an input; whether it is missing is in block S"),
    "order_in_subsection": ("Position of the exercise in its subsection", "not an input; orders the rows"),
    "earlier_answers": ("Answers the learner submitted before the exercise was shown",
                        "block H is built on these answers"),
    "subsection_order_is_special": ("The subsection's order number marks a special subsection in the release",
                                    "block S"),
    "is_remedial": ("The release marks the subsection as remedial", "block S"),
    "added_after_start": ("The release marks the subsection as added after the lesson started", "block S"),
    "from_bank": ("The release marks the exercise as taken from a bank", "block S"),
    "premade": ("The release marks the exercise as premade", "block S"),
    "lesson_missing": ("The lesson is not known", "block S"),
    "language_missing": ("The language is not known", "block S"),
    "subsection_position_missing": ("The subsection's position is not known", "block S"),
}


def rate_table(frame, column):
    """Activities and full-credit share for every value of a column (empty values shown as 'missing')."""
    values = frame[column].replace("", "missing")
    grouped = frame.groupby(values, observed=True)["correct"]
    return {str(key): {"activities": int(n), "full_credit_share": round(float(rate), 3)}
            for key, n, rate in zip(grouped.size().index, grouped.size(), grouped.mean())}


def quantiles(values):
    return {f"percentile_{int(q * 100)}": round(float(np.quantile(values, q)), 3) for q in QUANTILES}


def shares_if_learners_were_alike(rows, learner_ids):
    """The learners' full-credit shares in BOOTSTRAP_DRAWS simulations where every answer has its
    format's full-credit share, whoever the learner: one row per simulation, one column per learner."""
    part = rows[rows["learner_id"].isin(learner_ids)]
    chance = part["exercise_format"].map(rows.groupby("exercise_format")["correct"].mean()).to_numpy()
    codes = part["learner_id"].astype("category").cat.codes.to_numpy()
    sizes = np.bincount(codes)
    rng = np.random.default_rng(SEED)
    return np.array([np.bincount(codes, weights=(rng.random(len(chance)) < chance).astype(float)) / sizes
                     for _ in range(BOOTSTRAP_DRAWS)])


def by_earlier_answers(rows):
    """Full-credit share, its 95% learner-bootstrap interval and the share above the format's share
    (the answer's outcome minus its format's full-credit share) for every group of earlier answers."""
    rows = rows.assign(earlier_answer_bin=rows["earlier_answer_bin"].cat.remove_unused_categories())
    above = rows.groupby("earlier_answer_bin", observed=True)["above_format_share"].mean()
    return {"learners": int(rows["learner_id"].nunique()), "activities": len(rows),
            "full_credit": rate_table(rows, "earlier_answer_bin"),
            "interval_95_learner_bootstrap": full_credit_intervals(rows, "earlier_answer_bin"),
            "above_format_share": {str(key): round(float(value), 3) for key, value in above.items()}}


def spread_if_learners_were_alike(rows, learner_ids):
    """Spread of learner shares if every answer had its format's full-credit share (simulated)."""
    return float(np.mean(np.std(shares_if_learners_were_alike(rows, learner_ids), axis=1, ddof=1)))


def by_group(rows, column):
    """Full-credit share with its 95% learner-bootstrap interval for every value of a column."""
    rows = rows.assign(**{column: rows[column].replace("", "missing")})
    return {"full_credit": rate_table(rows, column), "interval_95_learner_bootstrap": full_credit_intervals(rows, column)}


def partial_credit_by_format(rows):
    """For every format, the share of answers with no part right, some parts right, or full credit."""
    share = rows["share_of_parts_correct"]
    kind = np.select([share == 0, share == 1], ["no_part_right", "full_credit"], "some_parts_right")
    table = pd.crosstab(rows["exercise_format"], kind, normalize="index")
    return {exercise_format: {key: round(float(table.loc[exercise_format].get(key, 0.0)), 3)
                              for key in PARTIAL_CREDIT_LABELS} for exercise_format in table.index}


def by_thirds_within_format(rows, column, formats):
    """Within each format, the share of full credit in each third of a text measure, with its 95%
    learner-bootstrap interval; ties stay in one group, so a format can have fewer than three."""
    result = {}
    for exercise_format, part in rows.groupby("exercise_format"):
        if formats and exercise_format not in formats:
            continue
        part = part.dropna(subset=[column])
        part = part.assign(third=pd.qcut(part[column], TEXT_GROUPS, labels=False, duplicates="drop"))
        intervals = full_credit_intervals(part, "third")
        result[exercise_format] = [{"median_value": round(float(group[column].median()), 3), "answers": len(group),
                                    "full_credit_share": round(float(group["correct"].mean()), 3),
                                    "interval_95": intervals[str(third)]}
                                   for third, group in part.groupby("third")]
    return result


def describe(rows, texts):
    """The rows with their text measures and history bins added, and the description of step 2
    (counts, shares of full credit and distributions) written to data_description.json."""
    text = rows["activity_id"].map(lambda key: texts[key]["whole_text"])
    rows = rows.assign(characters=text.str.len(), words=text.str.split().str.len(),
                       options=rows["activity_id"].map(lambda key: len(texts[key]["options"])
                                                       + sum(map(len, texts[key]["blank_option_groups"]))
                                                       + len(texts[key]["items"]) + len(texts[key]["left_items"])),
                       earlier_answer_bin=pd.cut(rows["earlier_answers"], EARLIER_ANSWER_BINS,
                                                 labels=EARLIER_ANSWER_LABELS),
                       above_format_share=rows["correct"] - rows["exercise_format"].map(
                           rows.groupby("exercise_format")["correct"].mean()),
                       times_exercise_shown=rows["exercise_id"].map(rows["exercise_id"].value_counts()),
                       exercise_kind=[exercise_kind(exercise_format, texts[key]) for key, exercise_format
                                      in zip(rows["activity_id"], rows["exercise_format"])],
                       option_overlap=extended_structure(rows, texts)["max_word_overlap_between_options"].to_numpy())
    learners = rows.groupby("learner_id")["correct"].agg(["size", "mean"])
    staying = learners.index[learners["size"] >= SAME_LEARNERS_ACTIVITIES]
    same_learners = rows[rows["learner_id"].isin(staying) & (rows["earlier_answers"] < SAME_LEARNERS_ACTIVITIES)]
    frequent = learners[learners["size"] >= FREQUENT_LEARNER_ACTIVITIES]
    counts = learners["size"].sort_values(ascending=False)
    repeats = pd.cut(rows["times_exercise_shown"], EXERCISE_REPEAT_BINS, labels=EXERCISE_REPEAT_LABELS)
    return rows, {
        "full_credit_share": round(float(rows["correct"].mean()), 3),
        "categorical_fields": {column: rate_table(rows, column) for column in CATEGORICAL},
        "flags": {column: {"true_activities": int(rows[column].sum()),
                           "true_share": round(float(rows[column].mean()), 3),
                           "full_credit_share_when_true": round(float(rows.loc[rows[column], "correct"].mean()), 3)
                           if rows[column].any() else None} for column in FLAGS},
        "missing_values": {column: int((rows[column] == "").sum())
                           for column in ("lesson", "language", "topic_category", "subsection_position")},
        "lesson_language_and_topic_missing_on_the_same_activities": bool(
            ((rows["lesson"] == "") == (rows["language"] == "")).all()
            and ((rows["lesson"] == "") == (rows["topic_category"] == "")).all()),
        "continuous_fields": {
            "section_order": quantiles(rows["section_order"]),
            "earlier_answers": quantiles(rows["earlier_answers"]),
            "characters": quantiles(rows["characters"]),
            "words": quantiles(rows["words"]),
            "options_or_items": quantiles(rows["options"]),
        },
        "full_credit_by_earlier_answers": rate_table(rows, "earlier_answer_bin"),
        "full_credit_by_earlier_answers_interval_95_learner_bootstrap":
            full_credit_intervals(rows, "earlier_answer_bin"),
        "by_earlier_answers": {
            "all_learners": by_earlier_answers(rows),
            "same_learners_in_every_group": {
                "rule": f"learners with {SAME_LEARNERS_ACTIVITIES} or more activities, their first "
                        f"{SAME_LEARNERS_ACTIVITIES} answers",
                **by_earlier_answers(same_learners)},
        },
        "words_by_format": {key: quantiles(part) for key, part in rows.groupby("exercise_format")["words"]},
        "learner_differences": {
            "activities_per_learner": quantiles(learners["size"]),
            "share_of_activities_from_top_10_percent_of_learners":
                round(float(counts.iloc[:len(counts) // 10].sum() / counts.sum()), 3),
            "learners_with_5_or_more_activities": len(frequent),
            "their_full_credit_share": quantiles(frequent["mean"]),
            "spread_of_their_full_credit_share": round(float(frequent["mean"].std()), 3),
            "spread_expected_if_learners_were_alike_given_their_formats": round(
                spread_if_learners_were_alike(rows, frequent.index), 3),
        },
        "exercises": {
            "distinct_exercises": int(rows["exercise_id"].nunique()),
            "activities_per_exercise": quantiles(rows["exercise_id"].value_counts()),
            "activities_by_times_their_exercise_is_shown": {
                str(key): int(n) for key, n in repeats.value_counts().reindex(EXERCISE_REPEAT_LABELS).items()},
        },
        "full_credit_by_group": {column: by_group(rows, column) for column in ("account_class", "language")},
        "partial_credit_by_format": partial_credit_by_format(rows),
        "full_credit_by_exercise_kind": by_group(rows, "exercise_kind"),
        "text_difficulty_within_format": {measure: by_thirds_within_format(rows, measure, formats)
                                          for measure, (_, formats) in TEXT_MEASURES.items()},
    }


def field_values(values):
    """A short description of a field's values: levels for text, share true for flags, range for numbers."""
    present = values[values.astype(str) != ""]
    if values.dtype == bool:
        return f"true on {values.mean():.1%}"
    if pd.api.types.is_numeric_dtype(values):
        return f"median {present.median():g}, from {present.min():g} to {present.max():g}"
    shares = present.value_counts(normalize=True)
    common = ", ".join(f"{str(key).replace('_', ' ')} {share:.0%}" for key, share in shares.head(3).items())
    return f"{len(shares)} values; most common: {common}"


def variable_catalogue(rows):
    """The fields of the table as a markdown table: meaning, kind, values in development, missing, use."""
    lines = [f"# The fields of the table ({len(rows):,} development first answers)", "",
             "Written by step 2. Kind: outcome, identifier, category, number or flag (yes/no). "
             "Missing: share of development rows without a value. The text of every exercise is a separate "
             "table, read by blocks S, T and R.", "",
             "| Field | Meaning | Kind | Values in development | Missing | Use in the study |",
             "| --- | --- | --- | --- | ---: | --- |"]
    for column, (meaning, use) in FIELD_MEANINGS.items():
        values = rows[column]
        kind = ("outcome" if column in ("correct", "share_of_parts_correct")
                else "identifier" if column.endswith("_id")
                else "flag" if values.dtype == bool
                else "category" if column in RELEASE_CATEGORIES or column in CATEGORICAL
                or column == "subsection_position" else "number")
        missing = float((values.astype(str) == "").mean() + values.isna().mean())
        shown = (f"{values.nunique():,} distinct" if kind == "identifier"
                 else f"mean {values.mean():.3f}" if kind == "outcome" else field_values(values))
        lines.append(f"| `{column}` | {meaning} | {kind} | {shown} | {missing:.1%} | {use} |")
    lines += ["", f"Block S reads the {len(RELEASE_CATEGORIES)} categories and the {len(RELEASE_NUMBERS)} numbers "
              "and flags marked *block S*, plus 7 simple quantities of the text (protocol section 4)."]
    return "\n".join(lines) + "\n"


def wording_by_fold(rows):
    """Share of new wording in every outer fold, and full credit on new wording and near matches."""
    result = {}
    for fold in range(1, NUMBER_OF_FOLDS + 1):
        part = rows[rows["development_fold"] == fold]
        new = pd.Series(dataset.new_wording_rows(outer_name(fold), part["activity_id"]), index=part.index)
        fitting_exercises = set(rows.loc[rows["development_fold"] != fold, "exercise_id"])
        identical = part.loc[~new, "exercise_id"].isin(fitting_exercises)
        result[outer_name(fold)] = {"activities": len(part), "new_wording_share": round(float(new.mean()), 3),
                                        "full_credit_new_wording": round(float(part.loc[new, "correct"].mean()), 3),
                                        "full_credit_near_matches": round(float(part.loc[~new, "correct"].mean()), 3),
                                        "near_matches_shown_identically_to_a_fitting_learner":
                                            round(float(identical.mean()), 3)}
    return result


def highest_similarity(table, texts):
    """For the scored rows of the 5 outer splits, the highest similarity of the exercise text with a
    text of the fitting learners or of the learner's earlier answers (new wording: below
    NEW_WORDING_MAX_SIMILARITY)."""
    index = WordingIndex([texts[key]["whole_text"] for key in table["activity_id"]])
    earlier_rows = dataset.history_rows(table)
    return np.concatenate([index.highest_similarity(fitting.nonzero()[0], scored.nonzero()[0], earlier_rows)
                           for _, fitting, scored in (outer_split(table, fold) for fold in FOLDS)])


def similarity_summary(values):
    return {"scored_rows_of_the_5_outer_splits": len(values), **quantiles(values),
            "share_below_threshold": {str(threshold): round(float((values < threshold).mean()), 3)
                                      for threshold in NEARBY_THRESHOLDS}}


def draw_similarity(values, summary, target):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    # Identical texts have similarity 1 up to rounding: clipped so that they fall in the last bin.
    ax.hist(np.minimum(values, 1), bins=np.linspace(0, 1, 51), color="#4C72B0", edgecolor="white")
    ax.axvline(NEW_WORDING_MAX_SIMILARITY, color="#C44E52", linewidth=1.5)
    ax.text(NEW_WORDING_MAX_SIMILARITY - 0.01, ax.get_ylim()[1] * 0.6,
            f"{NEW_WORDING_MAX_SIMILARITY}: new wording on the left", color="#C44E52", fontsize=8, ha="right", va="top")
    last_bar = int((values >= 0.98).sum())
    ax.annotate(f"near matches with\nsimilarity 0.98 to 1\n({last_bar:,})", (0.99, last_bar), xytext=(-8, -4),
                textcoords="offset points", ha="right", va="top", fontsize=8)
    shares = summary["share_below_threshold"]
    ax.text(0.02, 0.97, "Share with new wording, by threshold:\n"
            + "\n".join(f"below {key}: {share:.0%}" for key, share in shares.items()
                        if float(key) in FIGURE_THRESHOLDS),
            transform=ax.transAxes, va="top", fontsize=8)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Highest similarity with a text the forecast could have seen\n"
                  "(character 3-5-gram cosine with the fitting learners' texts and the learner's earlier texts)")
    ax.set_ylabel("Scored first answers")
    ax.set_title(f"How new is the wording? The scored answers of the 5 outer folds ({len(values):,})")
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)


def draw_data_overview(rows, description, wording, target):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))

    formats = description["categorical_fields"]["exercise_format"]
    names = sorted(formats, key=lambda key: formats[key]["full_credit_share"])
    ax = axes[0, 0]
    ax.barh(range(len(names)), [formats[key]["full_credit_share"] for key in names], color="#4C72B0")
    ax.set_yticks(range(len(names)), [f"{key.replace('_', ' ')} (n={formats[key]['activities']:,})" for key in names],
                  fontsize=8)
    ax.axvline(description["full_credit_share"], color="grey", linestyle="--", linewidth=1)
    ax.text(description["full_credit_share"] + 0.01, -0.45, "all formats", color="grey", fontsize=8, va="center")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of first answers with full credit")
    ax.set_title("(a) Full credit by exercise format")

    by_history = description["full_credit_by_earlier_answers"]
    ax = axes[0, 1]
    labels = list(by_history)
    shares = np.array([by_history[key]["full_credit_share"] for key in labels])
    intervals = description["full_credit_by_earlier_answers_interval_95_learner_bootstrap"]
    error = np.abs(np.array([intervals[key] for key in labels]).T - shares)
    ax.errorbar(range(len(labels)), shares, yerr=error, marker="o", capsize=3, color="#4C72B0",
                label="all learners")
    same = description["by_earlier_answers"]["same_learners_in_every_group"]
    same_labels = list(same["full_credit"])
    same_shares = np.array([same["full_credit"][key]["full_credit_share"] for key in same_labels])
    same_error = np.abs(np.array([same["interval_95_learner_bootstrap"][key] for key in same_labels]).T
                        - same_shares)
    ax.errorbar(np.arange(len(same_labels)) + 0.15, same_shares, yerr=same_error, marker="s", capsize=3,
                color="#DD8452", label=f"the same {same['learners']} learners in every group (those with "
                                       f"{SAME_LEARNERS_ACTIVITIES}+ activities,\nover their first "
                                       f"{SAME_LEARNERS_ACTIVITIES} answers)")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Earlier answers of the same learner")
    ax.set_ylabel("Share with full credit (95% interval)")
    ax.set_title("(b) Full credit by number of earlier answers")

    learners = rows.groupby("learner_id")["correct"].agg(["size", "mean"])
    ax = axes[1, 0]
    frequent = learners.index[learners["size"] >= FREQUENT_LEARNER_ACTIVITIES]
    bins = np.linspace(0, 1, 21)
    ax.hist(learners.loc[frequent, "mean"], bins=bins, color="#4C72B0", edgecolor="white", label="observed")
    # The same learners if they were alike: the simulated shares, in learners per simulation.
    simulated = shares_if_learners_were_alike(rows, frequent)
    ax.hist(simulated.ravel(), bins=bins, weights=np.full(simulated.size, 1 / len(simulated)), histtype="step",
            color="#C44E52", linewidth=1.5, label="if learners were alike")
    ax.set_xlabel("Learner's share of full-credit first answers")
    ax.set_ylabel(f"Learners ({FREQUENT_LEARNER_ACTIVITIES} or more activities)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    spread = description["learner_differences"]
    ax.text(0.02, 0.97, f"spread (SD) {spread['spread_of_their_full_credit_share']:.2f}\n"
            "expected by chance, given the formats "
            f"{spread['spread_expected_if_learners_were_alike_given_their_formats']:.2f}",
            transform=ax.transAxes, va="top", fontsize=8)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, 0.86))
    ax.set_title("(c) Learners differ more than chance")

    ax = axes[1, 1]
    folds = list(wording)
    x = np.arange(len(folds))
    ax.bar(x - 0.2, [wording[f]["full_credit_new_wording"] for f in folds], 0.4, label="new wording", color="#4C72B0")
    ax.bar(x + 0.2, [wording[f]["full_credit_near_matches"] for f in folds], 0.4, label="near matches", color="#DD8452")
    ax.set_xticks(x, [f"fold {f.split('_')[-1]}\n{wording[f]['new_wording_share']:.0%} new" for f in folds], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share with full credit")
    ax.set_title("(d) Full credit: new wording vs near matches")
    ax.legend(fontsize=8, loc="upper right", ncol=2)

    fig.suptitle(f"Development data: {rows['learner_id'].nunique():,} learners, {len(rows):,} first answers",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)


def draw_distributions(rows, description, target):
    """Four plain counts: activities per learner, how often an exercise is shown, how many earlier
    answers a forecast can use, and how long the exercise texts are."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))

    ax = axes[0, 0]
    per_learner = rows.groupby("learner_id").size()
    # Logarithmic bins: most learners have a few activities, some have hundreds.
    ax.hist(per_learner, bins=np.unique(np.geomspace(1, per_learner.max() + 1, 25).astype(int)), color="#4C72B0",
            edgecolor="white")
    ax.set_xscale("log")
    median = per_learner.median()
    ax.axvline(median, color="#C44E52", linewidth=1.5)
    ax.text(median * 1.1, ax.get_ylim()[1] * 0.92, f"median {median:g}", color="#C44E52", fontsize=8)
    top = description["learner_differences"]["share_of_activities_from_top_10_percent_of_learners"]
    ax.text(0.97, 0.75, f"the most active 10% of learners\ngive {top:.0%} of the activities", transform=ax.transAxes,
            ha="right", fontsize=8)
    ax.set_xlabel("Activities of a learner (logarithmic scale)")
    ax.set_ylabel("Learners")
    ax.set_title("(a) Activities per learner")

    ax = axes[0, 1]
    repeats = description["exercises"]["activities_by_times_their_exercise_is_shown"]
    ax.bar(range(len(repeats)), list(repeats.values()), color="#4C72B0")
    for i, n in enumerate(repeats.values()):
        share = n / len(rows)
        ax.text(i, n, f"{n:,}\n({'<1%' if 0 < share < 0.005 else f'{share:.0%}'})", ha="center", va="bottom",
                fontsize=8)
    ax.set_xticks(range(len(repeats)), list(repeats), fontsize=8)
    ax.set_ylim(0, max(repeats.values()) * 1.2)
    ax.set_xlabel("The activity's exercise text is shown in development ...")
    ax.set_ylabel("Activities")
    ax.set_title("(b) Most exercise texts are shown once")

    ax = axes[1, 0]
    by_history = description["full_credit_by_earlier_answers"]
    ax.bar(range(len(by_history)), [item["activities"] for item in by_history.values()], color="#4C72B0")
    ax.set_xticks(range(len(by_history)), list(by_history))
    ax.set_xlabel("Earlier answers of the same learner when the exercise is shown")
    ax.set_ylabel("Activities")
    ax.set_title("(c) How much history a forecast can use")

    ax = axes[1, 1]
    words = rows["words"]
    ax.hist(words, bins=np.arange(0, np.quantile(words, 0.99) + 10, 5), color="#4C72B0", edgecolor="white")
    ax.axvline(words.median(), color="#C44E52", linewidth=1.5)
    ax.text(words.median() + 2, ax.get_ylim()[1] * 0.92, f"median {words.median():g} words", color="#C44E52",
            fontsize=8)
    ax.set_xlabel("Words in the displayed exercise (the longest 1% not drawn)")
    ax.set_ylabel("Activities")
    ax.set_title("(d) Length of the exercise texts")

    fig.suptitle("How the development data are spread", fontsize=12)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)


def draw_group_panel(ax, item, overall, title):
    """Full-credit share with its 95% learner-bootstrap interval for every value with enough answers."""
    names = sorted((key for key, value in item["full_credit"].items() if value["activities"] >= MIN_ANSWERS_DRAWN),
                   key=lambda key: item["full_credit"][key]["full_credit_share"])
    shares = np.array([item["full_credit"][key]["full_credit_share"] for key in names])
    intervals = np.array([item["interval_95_learner_bootstrap"][key] for key in names])
    ax.errorbar(shares, range(len(names)), xerr=np.abs(intervals.T - shares), fmt="o", capsize=3, color="#4C72B0")
    ax.set_yticks(range(len(names)), [f"{key.replace('_', ' ')} (n={item['full_credit'][key]['activities']:,})"
                                      for key in names], fontsize=8)
    ax.axvline(overall, color="grey", linestyle="--", linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlabel("Share with full credit (95% interval)")
    ax.set_title(title)


def draw_groups(description, target):
    groups = description["full_credit_by_group"]
    overall = description["full_credit_share"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw={"width_ratios": (1, 1, 1.3)})
    draw_group_panel(axes[0], groups["account_class"], overall, "(a) Full credit by account class")
    draw_group_panel(axes[1], groups["language"], overall,
                     f"(b) Full credit by language\n(fewer than {MIN_ANSWERS_DRAWN} answers: not drawn)")

    ax = axes[2]
    partial = description["partial_credit_by_format"]
    names = sorted(partial, key=lambda key: partial[key]["full_credit"])
    left = np.zeros(len(names))
    for key, label in PARTIAL_CREDIT_LABELS.items():
        widths = np.array([partial[name][key] for name in names])
        ax.barh(range(len(names)), widths, left=left, color=PARTIAL_CREDIT_COLORS[key], label=label)
        left += widths
    ax.set_yticks(range(len(names)), [name.replace("_", " ") for name in names], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of first answers")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
    ax.set_title("(c) Partial credit by format:\nwhat 'not full credit' hides")
    fig.text(0.01, 0.01, "Dashed line: all development answers. Intervals resample learners.", fontsize=8)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)


def draw_text_thirds(ax, item, label):
    """Three dots per format: the share of full credit in the lowest, middle and highest third of a
    text measure within that format."""
    names = list(item)
    for i, name in enumerate(names):
        groups = item[name]
        if len(groups) == 1:  # every answer of the format has the same value: one grey dot, no thirds
            group = groups[0]
            share, (low, high) = group["full_credit_share"], group["interval_95"]
            ax.errorbar(i, share, yerr=[[share - low], [high - share]], fmt="o", capsize=2, color="grey")
            ax.annotate(f"all {group['median_value']:g}:\nno thirds", (i, high), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=7, color="grey")
            continue
        for offset, group, color in zip(np.linspace(-0.2, 0.2, len(groups)), groups, TEXT_GROUP_COLORS[-len(groups):]):
            share, (low, high) = group["full_credit_share"], group["interval_95"]
            ax.errorbar(i + offset, share, yerr=[[share - low], [high - share]], fmt="o", capsize=2, color=color)
    ax.set_xticks(range(len(names)), [name.replace("_", " ") for name in names], fontsize=8)
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share with full credit (95% interval)")
    ax.legend(handles=[plt.Line2D([], [], marker="o", color=color, linestyle="", label=text)
                       for color, text in zip(TEXT_GROUP_COLORS, ("lowest third", "middle third", "highest third"))],
              fontsize=7, loc="lower right", title=label, title_fontsize=7)


def draw_kinds_and_text(description, target):
    overall = description["full_credit_share"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), gridspec_kw={"width_ratios": (1, 1.7, 0.8)})
    draw_group_panel(axes[0], description["full_credit_by_exercise_kind"], overall, "(a) Full credit by exercise kind")
    thirds = description["text_difficulty_within_format"]
    for ax, (measure, (label, _)), title in zip(axes[1:], TEXT_MEASURES.items(),
                                                ("(b) By length of the text, within each format",
                                                 "(c) By similarity of the options")):
        draw_text_thirds(ax, thirds[measure], label)
        ax.axhline(overall, color="grey", linestyle="--", linewidth=1)
        ax.set_title(title, fontsize=10)
    fig.text(0.01, 0.01, "Dashed line: all development answers. Intervals resample learners. A text measure is "
             "compared only within a format.", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(target, dpi=150)
    plt.close(fig)


def main():
    table = dataset.first_attempts()
    rows = table[table["group"] == "development"].copy()
    texts = dataset.exercise_texts()
    catalogue = variable_catalogue(rows)
    rows, description = describe(rows, texts)
    similarity = highest_similarity(table, texts)
    wording = wording_by_fold(rows)
    test = table[table["group"] == "test"]
    summary = {
        "development": {"learners": int(rows["learner_id"].nunique()), "activities": len(rows), **description},
        "test_size_only": {"learners": int(test["learner_id"].nunique()), "activities": len(test)},
        "new_wording_by_outer_fold": wording,
        "highest_similarity_of_scored_rows": similarity_summary(similarity),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "data_description.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "variable_catalogue.md").write_text(catalogue, encoding="utf-8")
    draw_data_overview(rows, description, wording, OUTPUT / "data_overview.png")
    draw_distributions(rows, description, OUTPUT / "distributions.png")
    draw_groups(description, OUTPUT / "full_credit_by_group.png")
    draw_kinds_and_text(description, OUTPUT / "exercise_kinds_and_text.png")
    draw_similarity(similarity, summary["highest_similarity_of_scored_rows"], OUTPUT / "new_wording_similarity.png")
    print(json.dumps({key: summary["development"][key] for key in ("learners", "activities", "full_credit_share")},
                     indent=2))


if __name__ == "__main__":
    main()
