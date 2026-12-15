"""Split the learners into development and test, and development into folds.

Whole learners go to one group: no learner has answers on both sides. Every draw is by bin of
number of activities, never by outcome or text. Which learners can enter the test also depends
on Scholé's starting code (see `draw_test_learners`)."""

from collections import Counter
import csv

import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from analysis_settings import (ACTIVITY_COUNT_BINS, ACTIVITY_COUNT_LABELS, NUMBER_OF_FOLDS, SEED,
                               TEST_SHARE)
from forecasting.data.grade_first_attempts import answered_exercises, share_of_parts_correct

SCHOLE_EVALUATION_LEARNERS = 111


def activity_bins(counts):
    return pd.cut(counts, bins=list(ACTIVITY_COUNT_BINS), labels=list(ACTIVITY_COUNT_LABELS))


def stratified_draw(counts, size):
    """Draw `size` learners at random within activity-count bins (counts: learner -> activities)."""
    counts = pd.Series(counts, dtype="int64").sort_index()
    _, drawn = next(StratifiedShuffleSplit(n_splits=1, test_size=size, random_state=SEED)
                    .split(counts.to_frame(), activity_bins(counts)))
    return set(counts.index[drawn])


def schole_starting_code_groups(raw_delivery):
    """The learners counted by Scholé's starting code, and the 111 of its evaluation group.

    Scholé's starting code is the forecasting code Scholé gave at the start of the project. It
    counted gradable first answers outside research accounts, with no exclusion for content
    quality, and drew its evaluation group of 111 learners by bin with seed 2027. The same rule
    and seed are re-run here."""
    with (raw_delivery / "prod" / "generations.csv").open(encoding="utf-8-sig", newline="") as source:
        owner = {row["generation"]: (row["learner"], row["account_class"]) for row in csv.DictReader(source)}
    counts = Counter()
    for activity, exercise_format, first in answered_exercises(raw_delivery, Counter()):
        learner, account_class = owner[activity["generation"]]
        share = share_of_parts_correct(exercise_format, activity.get("chunk") or {},
                                       first.get("modality_engagement", {}))
        if share is not None and account_class != "research_participant":
            counts[learner] += 1
    return set(counts), stratified_draw(counts, SCHOLE_EVALUATION_LEARNERS)


def draw_test_learners(activities_per_learner, schole_counted, schole_evaluation):
    """Draw the test learners.

    The test must not contain Scholé's evaluation group, whose outcomes were already read with
    the starting code. That group (111 learners) is first completed to 20% of the learners with
    learners drawn by bin among those the starting code did not count (all of them are research
    participants, since the starting code left research accounts out); it stays in development.
    The test, another 20% of the learners, is then drawn by bin from all the other learners."""
    learners = set(activities_per_learner)
    share = int(round(len(learners) * TEST_SHARE))
    never_counted = sorted(learners - schole_counted)
    completed = schole_evaluation | stratified_draw(
        {key: activities_per_learner[key] for key in never_counted}, share - len(schole_evaluation))
    remaining = sorted(learners - completed)
    test = stratified_draw({key: activities_per_learner[key] for key in remaining}, share)
    return test, completed - schole_evaluation


def development_folds(activities_per_learner, seed=SEED):
    """Assign every development learner to one of the folds 1..5, stratified by activity-count bin."""
    counts = pd.Series(activities_per_learner, dtype="int64").sort_index()
    splitter = StratifiedKFold(n_splits=NUMBER_OF_FOLDS, shuffle=True, random_state=seed)
    fold = pd.Series(0, index=counts.index)
    for number, (_, held_out) in enumerate(splitter.split(counts.to_frame(), activity_bins(counts)), start=1):
        fold.iloc[held_out] = number
    return fold.to_dict()
