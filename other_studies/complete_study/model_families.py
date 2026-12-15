"""The 20 model families of the complete study (protocol section 7): the report study's families
(forecasting/models/families.py) and those this study adds, with the tools its steps use.

The steps of the complete study import everything from here, so that one place says which families exist."""

import pandas as pd

from analysis_settings import AVERAGE_OF_TWO_WEIGHT, FAMILY_ORDER, LANGUAGE_MODELS, SEED, SEQUENCE_FAMILIES
from forecasting.models import families as report_families
from forecasting.models.families import (ALL_FOLDS, NEIGHBOUR_SETTINGS, TEXT_SETTINGS, average_of_logits,
                                         merged_forecasts, read_search, setting_for_json, still_at_edges)
from other_studies.complete_study.models.boosted_trees_and_mlp import BoostedTreesFamily, MLPFamily
from other_studies.complete_study.models.hierarchical import HierarchicalModel
from other_studies.complete_study.models.matrix_factorization import MatrixFactorization
from other_studies.complete_study.models.sequence_models import OtherSequenceFamily

__all__ = ["ALL_FOLDS", "AVERAGE_OF_TWO_WEIGHTS", "FROM_LOGISTIC", "NAMES", "TUNED_HERE", "average_of_logits",
           "completed_families", "lowest_two", "make_family", "merged_forecasts", "read_search", "setting_for_json",
           "still_at_edges", "tune_on_splits"]

NAMES = {**report_families.NAMES, "matrix_factorization": "Matrix factorization", "hierarchical": "Hierarchical",
         "boosted_trees": "Boosted trees", "mlp": "MLP", "sakt": "SAKT", "simplekt": "simpleKT", "akt": "AKT",
         "eernn": "EERNN", "ekt": "EKT", "smollm2_360m": "SmolLM2-360M", "qwen2_5_0_5b": "Qwen2.5-0.5B",
         "llama_3_2_1b": "Llama 3.2 1B", "average_of_two": "Average of two"}
# Settings each family takes from the logistic family tuned on the same splits, so that all read the
# text the same way.
FROM_LOGISTIC = {**report_families.FROM_LOGISTIC,
                 "boosted_trees": TEXT_SETTINGS + NEIGHBOUR_SETTINGS, "mlp": TEXT_SETTINGS + NEIGHBOUR_SETTINGS,
                 "matrix_factorization": TEXT_SETTINGS, "hierarchical": ("text_encoder", "text_fields"),
                 **{family: TEXT_SETTINGS for family in SEQUENCE_FAMILIES}}
# The families tuned locally; the language models run on a GPU, the average is built from the others.
TUNED_HERE = [family for family in FAMILY_ORDER if family not in LANGUAGE_MODELS and family != "average_of_two"]
AVERAGE_OF_TWO_WEIGHTS = (AVERAGE_OF_TWO_WEIGHT, 1 - AVERAGE_OF_TWO_WEIGHT)


def make_family(name, rows, blocks, seed=SEED):
    """The family's object; `seed` matters for the MLP, matrix factorization and the sequence models."""
    if name in report_families.NAMES:
        return report_families.make_family(name, rows, blocks, seed)
    if name == "boosted_trees":
        return BoostedTreesFamily(blocks)
    if name == "mlp":
        return MLPFamily(blocks, seed)
    if name == "matrix_factorization":
        return MatrixFactorization(rows, blocks, seed)
    if name == "hierarchical":
        return HierarchicalModel(rows, blocks)
    return OtherSequenceFamily(rows, blocks, name, seed)


def tune_on_splits(name, family, rows, splits, logistic_choice=None):
    """report_families.tune_on_splits, with the settings this study's families take from the logistic."""
    return report_families.tune_on_splits(name, family, rows, splits, logistic_choice, FROM_LOGISTIC)


def completed_families(folder, expected):
    """The families whose forecast file in `folder` has the expected number of rows, in the order
    of section 8 (the average of two is built from the others)."""
    return [name for name in FAMILY_ORDER if name != "average_of_two" and (folder / f"{name}.csv.gz").exists()
            and len(pd.read_csv(folder / f"{name}.csv.gz")) == expected]


def lowest_two(losses):
    """The two families with the lowest loss (ties: the simpler family)."""
    return sorted(losses, key=losses.get)[:2]
