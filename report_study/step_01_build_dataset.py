"""Step 1: from Scholé's delivery to the table of graded first attempts, its groups and folds.

Writes, in the data folder (learner-level, outside Git):
- first_attempts.csv.gz: one row per first attempt, with the release fields and the outcome
  (development rows only; the test outcomes go to test_outcomes.csv.gz, read only by the test steps);
- exercise_texts.jsonl.gz: the displayed text of every exercise;
- new_wording.csv.gz: for every split of protocol section 2, which scored rows have new wording.
- lesson_plays.csv.gz: the lesson screens (text, video, diagram, image) each learner played.
Writes, in results/report_study/step_01_build_dataset/ (counts only): dataset_summary.json and
dataset_overview.png, which shows how the delivery becomes the table and how alike the two groups are."""

import csv
import gzip
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis_settings import ACTIVITY_COUNT_LABELS, NUMBER_OF_FOLDS, SPECIAL_SUBSECTION_ORDER  # noqa: E402
from forecasting import paths  # noqa: E402
from forecasting.data.dataset import history_rows  # noqa: E402
from forecasting.data.exercise_text import exercise_fields, exercise_id, whole_text  # noqa: E402
from forecasting.data.grade_first_attempts import read_first_attempts  # noqa: E402
from forecasting.data.learner_groups import (activity_bins, development_folds, draw_test_learners,  # noqa: E402
                                             schole_starting_code_groups)
from forecasting.data.lesson_plays import read_lesson_plays  # noqa: E402
from forecasting.data.new_wording import WordingIndex  # noqa: E402
from forecasting.data.splits import development_splits, test_split  # noqa: E402

OUTPUT = paths.REPORT_STUDY_RESULTS / "step_01_build_dataset"
# The tables of the delivery that release_fields reads, with the key column of each.
DELIVERY_TABLE_KEYS = {"generations": "generation", "rounds": "round", "curricula": "curriculum",
                       "templates": "template"}
# The reasons of the delivery's left-out activities, grouped for the figure (the JSON keeps every reason).
LEFT_OUT_GROUPS = {"not_a_graded_exercise": "not a graded exercise (text, video, role-play, ...)",
                   "decision_tree_exercises": "decision tree: no right answer",
                   "never_answered_or_only_skipped": "never answered, or only skipped"}
CONTENT_PROBLEM = "content that cannot be graded reliably"  # every other reason
GROUP_COLORS = {"development": "#4C72B0", "test": "#DD8452"}


def read_table(name):
    """A table of the delivery as a dict: key column -> row."""
    with (paths.RAW_DELIVERY / "prod" / f"{name}.csv").open(encoding="utf-8-sig", newline="") as source:
        return {row[DELIVERY_TABLE_KEYS[name]]: row for row in csv.DictReader(source)}


def release_fields(attempt, tables):
    """The fields Scholé's release gives for an exercise, known before the learner answers."""
    generation = tables["generations"][attempt["generation"]]
    delivery = tables["rounds"][attempt["activity_id"]]
    template = tables["templates"].get(tables["curricula"][generation["curriculum"]]["template"], {})
    return {
        "learner_id": generation["learner"], "account_class": generation["account_class"],
        "curriculum": generation["curriculum"], "lesson": generation["lesson"],
        "section": generation["section"], "subsection": generation["subsection"],
        "subsection_position": generation["subsection_pos"],
        "lesson_class": generation["lesson_class"], "topic_category": template.get("category", ""),
        "language": template.get("language", ""),
        "section_order": int(generation["section_order"]),
        "subsection_order_is_special": int(generation["subsection_order"]) >= SPECIAL_SUBSECTION_ORDER,
        "is_remedial": generation["is_remedial"] == "True",
        "added_after_start": generation["added_after_start"] == "True",
        "from_bank": delivery["from_bank"] == "True", "premade": delivery["premade"] == "True",
        "lesson_missing": not generation["lesson"], "language_missing": not template.get("language"),
        "subsection_position_missing": not generation["subsection_pos"],
        "order_in_subsection": int(delivery["order"]),
        "shown_at": delivery["created_at"],
    }


def new_wording_table(table, texts):
    """One row per split and scored activity: the split's name and whether the wording is new."""
    index = WordingIndex(texts)
    earlier_rows = history_rows(table)
    parts = []
    for name, fitting, scored in [*development_splits(table), test_split(table)]:
        scored_rows = scored.nonzero()[0]
        flags = index.new_wording(fitting.nonzero()[0], scored_rows, earlier_rows)
        parts.append(pd.DataFrame({"split": name, "activity_id": table["activity_id"].to_numpy()[scored_rows],
                                   "new_wording": flags}))
    return pd.concat(parts, ignore_index=True)


def dataset_summary(table, activities, left_out, schole_evaluation, completing, plays, wording):
    """The counts of results/report_study/step_01_build_dataset/dataset_summary.json."""
    learners = table.drop_duplicates("learner_id").set_index("learner_id")
    bins = activity_bins(pd.Series(activities)).astype(str)
    return {
        "graded_first_attempts": len(table),
        "learners": len(learners),
        "delivered_exercises_left_out_by_reason": dict(sorted(left_out.items())),
        "groups": {name: {"learners": int((learners["group"] == name).sum()),
                          "activities": int((table["group"] == name).sum()),
                          "learners_by_activity_count": bins[learners.index[learners["group"] == name]]
                          .value_counts().reindex(list(ACTIVITY_COUNT_LABELS)).to_dict(),
                          "learners_by_account_class": learners.loc[learners["group"] == name, "account_class"]
                          .value_counts().sort_index().to_dict()}
                   for name in ("development", "test")},
        "schole_evaluation_group": {
            "learners": len(schole_evaluation),
            "in_development": len(schole_evaluation & set(learners.index[learners["group"] == "development"])),
            "completing_learners": len(completing),
            "completing_learners_by_account_class": learners.loc[sorted(completing), "account_class"]
            .value_counts().to_dict()},
        "lesson_plays": {"plays": len(plays), "screens": int(plays["screen"].nunique()),
                         "learners": int(plays["learner_id"].nunique()),
                         "plays_by_kind": plays["kind"].value_counts().sort_index().to_dict()},
        "rows_whose_history_differs_from_all_earlier_submissions": int(
            (table["earlier_answers"] != table.groupby("learner_id").cumcount()).sum()),
        "development_folds": {str(k): {"learners": int((learners["development_fold"] == k).sum()),
                                       "activities": int((table["development_fold"] == k).sum())}
                              for k in range(1, NUMBER_OF_FOLDS + 1)},
        "new_wording_by_split": {name: {"scored_activities": len(part), "new_wording": int(part["new_wording"].sum()),
                                        "share": round(float(part["new_wording"].mean()), 4)}
                                 for name, part in wording.groupby("split", sort=False)},
    }


def draw_overview(summary, target):
    """(a) From the delivered activities to the graded first answers; (b, c) the learners of the
    two groups by number of activities and by account class, as shares, to show that they are alike."""
    left_out = summary["delivered_exercises_left_out_by_reason"]
    steps = {label: left_out[reason] for reason, label in LEFT_OUT_GROUPS.items()}
    steps[CONTENT_PROBLEM] = sum(n for reason, n in left_out.items() if reason not in LEFT_OUT_GROUPS)
    groups = summary["groups"]
    delivered = summary["graded_first_attempts"] + sum(left_out.values())
    # One bar per stage: what was delivered, what is left out (negative), what is kept and how it is split.
    bars = [("delivered activities", delivered, "#8C8C8C"),
            *[(f"left out: {label}", -n, "#C44E52") for label, n in steps.items()],
            ("kept: graded first answers", summary["graded_first_attempts"], "#2E7D32"),
            *[(f"of which {name}", groups[name]["activities"], GROUP_COLORS[name]) for name in GROUP_COLORS]]

    fig = plt.figure(figsize=(11, 7.5))
    grid = fig.add_gridspec(2, 2, height_ratios=(1.2, 1))
    ax = fig.add_subplot(grid[0, :])
    for i, (label, n, color) in enumerate(bars):
        ax.barh(i, abs(n), color=color)
        ax.text(abs(n) + delivered * 0.005, i, f"{'−' if n < 0 else ''}{abs(n):,}", va="center", fontsize=8)
    ax.set_yticks(range(len(bars)), [label for label, _, _ in bars], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, delivered * 1.1)
    ax.set_xlabel("Activities")
    ax.xaxis.set_major_formatter("{x:,.0f}")
    ax.set_title("(a) From the delivery to the table: one row per graded first answer")

    for ax, key, title in ((fig.add_subplot(grid[1, 0]), "learners_by_activity_count",
                            "(b) Learners by number of activities"),
                           (fig.add_subplot(grid[1, 1]), "learners_by_account_class",
                            "(c) Learners by account class")):
        names = list(groups["development"][key])
        x = np.arange(len(names))
        for shift, group in ((-0.2, "development"), (0.2, "test")):
            counts = np.array([groups[group][key].get(name, 0) for name in names])
            shares = counts / counts.sum()
            ax.bar(x + shift, shares, 0.4, color=GROUP_COLORS[group],
                   label=f"{group} ({groups[group]['learners']} learners)")
            for position, count, share in zip(x + shift, counts, shares):
                ax.text(position, share + 0.01, str(count), ha="center", fontsize=7)
        ax.set_xticks(x, [name.replace("_", "\n") for name in names], fontsize=8)
        ax.set_ylabel("Share of the group's learners\n(number of learners above each bar)")
        ax.set_ylim(0, 0.6)
        ax.legend(fontsize=8)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)


def main():
    attempts, left_out = read_first_attempts(paths.RAW_DELIVERY)
    tables = {name: read_table(name) for name in DELIVERY_TABLE_KEYS}
    rows, texts = [], {}
    for attempt in attempts:
        fields = exercise_fields(attempt["exercise_format"], attempt["content"])
        texts[attempt["activity_id"]] = {"activity_id": attempt["activity_id"], "whole_text": whole_text(fields),
                                         **fields}
        rows.append({"activity_id": attempt["activity_id"], "generation": attempt["generation"],
                     "submitted_at": attempt["submitted_at"],
                     "exercise_id": exercise_id(attempt["exercise_format"], fields),
                     "exercise_format": attempt["exercise_format"],
                     **release_fields(attempt, tables), "correct": attempt["correct"],
                     "share_of_parts_correct": attempt["share_of_parts_correct"]})
    table = pd.DataFrame(rows)
    for column in ("shown_at", "submitted_at"):
        table[column] = pd.to_datetime(table[column], utc=True, format="ISO8601")
    table = table.sort_values(["learner_id", "submitted_at", "order_in_subsection", "activity_id"], ignore_index=True)
    # A forecast is made when the exercise is shown: its history is the learner's answers
    # submitted before that moment (rows are in submission order within each learner).
    table["earlier_answers"] = np.concatenate([
        np.searchsorted(part["submitted_at"].to_numpy(), part["shown_at"].to_numpy())
        for _, part in table.groupby("learner_id", sort=False)])

    activities = table["learner_id"].value_counts().sort_index().to_dict()
    schole_counted, schole_evaluation = schole_starting_code_groups(paths.RAW_DELIVERY)
    test_learners, completing = draw_test_learners(activities, schole_counted, schole_evaluation)
    table["group"] = ["test" if learner in test_learners else "development" for learner in table["learner_id"]]
    folds = development_folds({key: count for key, count in activities.items() if key not in test_learners})
    table["development_fold"] = table["learner_id"].map(folds).astype("Int64")

    wording = new_wording_table(table, [texts[key]["whole_text"] for key in table["activity_id"]])

    paths.PREPARED.mkdir(parents=True, exist_ok=True)
    test = table["group"] == "test"
    outcomes = ["correct", "share_of_parts_correct"]
    table.loc[test, ["activity_id", *outcomes]].to_csv(paths.TEST_OUTCOMES, index=False,
                                                       compression=paths.REPEATABLE_GZIP)
    table["correct"] = table["correct"].where(~test).astype("Int64")
    table["share_of_parts_correct"] = table["share_of_parts_correct"].where(~test)
    table.to_csv(paths.FIRST_ATTEMPTS, index=False, compression=paths.REPEATABLE_GZIP)
    lines = "".join(json.dumps(texts[key], ensure_ascii=False) + "\n" for key in table["activity_id"])
    paths.EXERCISE_TEXTS.write_bytes(gzip.compress(lines.encode("utf-8"), mtime=0))
    wording.to_csv(paths.NEW_WORDING, index=False, compression=paths.REPEATABLE_GZIP)
    plays = read_lesson_plays(paths.RAW_DELIVERY, set(table["learner_id"]))
    plays.to_csv(paths.LESSON_PLAYS, index=False, compression=paths.REPEATABLE_GZIP)

    summary = dataset_summary(table, activities, left_out, schole_evaluation, completing, plays, wording)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    draw_overview(summary, OUTPUT / "dataset_overview.png")
    print(json.dumps({key: summary[key] for key in ("graded_first_attempts", "learners", "groups")}, indent=2))


if __name__ == "__main__":
    main()
