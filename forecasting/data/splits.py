"""The splits of protocol section 2: 5 outer splits of development and 4 inner splits in each.

A split is (name, fitting rows, scored rows), with boolean masks over the rows of a table that
has the columns `group` and `development_fold`."""

from analysis_settings import NUMBER_OF_FOLDS

FOLDS = range(1, NUMBER_OF_FOLDS + 1)


def outer_name(outer):
    return f"outer_fold_{outer}"


def inner_name(outer, inner):
    return f"outer_fold_{outer}_inner_fold_{inner}"


def inner_names(outer):
    """The names of the outer fold's 4 inner splits."""
    return [inner_name(outer, inner) for inner in FOLDS if inner != outer]


def outer_split(table, outer):
    """(name, fitting rows, scored rows): fit on the other 4 development folds, score the fold `outer`."""
    fold, development = table["development_fold"].fillna(0).astype(int), table["group"] == "development"
    return outer_name(outer), (development & (fold != outer)).to_numpy(), (fold == outer).to_numpy()


def inner_splits(table, outer):
    """The outer fold's 4 inner splits: in each, fit on 3 of the other folds and score the fourth;
    the fold `outer` is never used."""
    fold, development = table["development_fold"].fillna(0).astype(int), table["group"] == "development"
    return [(inner_name(outer, inner),
             (development & (fold != outer) & (fold != inner)).to_numpy(), (fold == inner).to_numpy())
            for inner in FOLDS if inner != outer]


def development_splits(table):
    """All 25 splits: each outer split followed by its 4 inner splits."""
    return [split for outer in FOLDS for split in (outer_split(table, outer), *inner_splits(table, outer))]


def test_split(table):
    """("test", fitting rows, scored rows): fit on every development learner, score the test learners."""
    development = (table["group"] == "development").to_numpy()
    return "test", development, ~development
