"""The model families of the report study, as steps 5 and 6 tune them, and the tools to tune and read them.

A family is an object with forecast(split, setting) -> probabilities of the split's scored rows.
Its setting is chosen on a list of splits by the inner loss of forecasting/models/tuning.py. The complete
study adds its own families to these (other_studies/complete_study/model_families.py)."""

import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from analysis_settings import (BASELINES, GRIDS, LOGISTIC_SEARCH_ORDER, LOGISTIC_SEARCH_PASSES,
                               LOGISTIC_SEARCH_START, PROBABILITY_CLIP, SEED)
from forecasting.data import dataset
from forecasting.features.input_blocks import input_set_name
from forecasting.models.bkt import KnowledgeTracing
from forecasting.models.dkt import SequenceFamily
from forecasting.models.logistic_regression import LogisticFamily
from forecasting.models.rasch_afm_pfa import AnswerSequenceRegression
from forecasting.models.tuning import SettingSearch, always, inner_loss_table, is_widenable, setting_key, tune
from forecasting.models.very_basic_baselines import forecast as baseline_forecast, history_successes

TEXT_SETTINGS = ("text_encoder", "text_fields", "components_per_field")
NEIGHBOUR_SETTINGS = ("neighbours_k", "neighbour_weight_power")
# Settings a family takes from the logistic family tuned on the same splits, so that both read the text
# the same way (docs/PROTOCOL.md, section 7, shared settings).
FROM_LOGISTIC = {"dkt": TEXT_SETTINGS}
NAMES = {"very_basic_baselines": "Very basic baseline", "bkt": "BKT", "rasch": "Rasch", "afm": "AFM", "pfa": "PFA",
         "logistic": "Logistic", "dkt": "DKT"}


class VeryBasicBaselines:
    """The four baselines of section 5 as one family: the setting is which baseline."""

    def __init__(self, rows):
        self.rows, self.successes = rows, history_successes(rows)

    def forecast(self, split, setting):
        _, fitting, scored = split
        return baseline_forecast(self.rows, fitting, scored, self.successes)[setting["baseline"]].to_numpy()


def make_family(name, rows, blocks, seed=SEED):
    """The family's object; `seed` matters for DKT."""
    if name == "very_basic_baselines":
        return VeryBasicBaselines(rows)
    if name == "bkt":
        return KnowledgeTracing(rows)
    if name in ("rasch", "afm", "pfa"):
        return AnswerSequenceRegression(rows, name)
    if name == "logistic":
        return LogisticFamily(blocks)
    return SequenceFamily(rows, blocks, name, seed)


def family_grid(name, logistic_choice, from_logistic=FROM_LOGISTIC):
    """The family's grid; the settings it takes from the logistic family have a single value."""
    if name == "very_basic_baselines":
        return {"baseline": list(BASELINES)}
    grid = dict(GRIDS[name])
    if name in from_logistic:
        grid.update({setting: [logistic_choice[setting]] for setting in from_logistic[name]})
    return grid


def logistic_setting_matters(name, setting):
    """The text settings matter only with block T in the input set, the neighbour settings only with R."""
    if name in TEXT_SETTINGS:
        return "text" in setting["input_set"]
    if name in NEIGHBOUR_SETTINGS:
        return "other_learners" in setting["input_set"]
    return True


def logistic_search(search, grid):
    """The logistic family's grid is too large to try whole: one setting at a time (section 7)."""
    return search.coordinate_search(grid, LOGISTIC_SEARCH_ORDER, LOGISTIC_SEARCH_START, LOGISTIC_SEARCH_PASSES)


def full_grid_search(search, grid):
    """Every setting of a small grid (section 7)."""
    return search.grid_search(grid)


def setting_for_json(setting):
    """A setting for the JSON files: input sets as H+S+..., the rest as is."""
    return {key: input_set_name(value) if key == "input_set" else value for key, value in setting.items()}


def setting_from_json(setting):
    names = {input_set_name(value): value for value in GRIDS["logistic"]["input_set"]}
    return {key: names[value] if key == "input_set" else value for key, value in setting.items()}


# The key of the final tuning in a search file: the setting chosen on all five development folds.
ALL_FOLDS = "all_development_folds"


def read_search(path):
    """A search file: {fold: record}, with each chosen setting as the code uses it."""
    record = json.loads(path.read_text(encoding="utf-8"))
    for fold in record.values():
        fold["chosen"] = setting_from_json(fold["chosen"])
    return record


def tune_on_splits(name, family, rows, splits, logistic_choice=None, from_logistic=FROM_LOGISTIC):
    """Choose the family's setting on these splits. Returns the search (with every forecast it
    made), the chosen setting and the record of the search for the JSON file."""
    search = SettingSearch(family.forecast, rows, splits, logistic_setting_matters if name == "logistic" else always)
    chosen, grid, widenings = tune(search, family_grid(name, logistic_choice, from_logistic),
                                     logistic_search if name == "logistic" else full_grid_search)
    table = inner_loss_table(search)
    record = {"chosen": setting_for_json(chosen), "inner_log_loss_on_new_wording": search.losses[setting_key(chosen)],
              "widenings": widenings, "final_grid": {key: [setting_for_json({key: v})[key] for v in values]
                                                     for key, values in grid.items()},
              "settings_evaluated": len(table), "inner_losses": [[setting_for_json(s), loss] for s, loss in table]}
    return search, chosen, record


def still_at_edges(name, search):
    """{fold: {setting: value}} for the numeric settings chosen at an edge of their final grid, that is,
    where widening stopped: at the limit of widenings, or at the lowest possible count."""
    edges = {}
    for fold, item in search.items():
        chosen = item["chosen"]
        at_edge = {key: chosen[key] for key, values in item["final_grid"].items()
                   if is_widenable(values) and chosen[key] in (values[0], values[-1])
                   and (name != "logistic" or logistic_setting_matters(key, chosen))}
        if at_edge:
            edges[fold] = at_edge
    return edges


def merged_forecasts(files, rows):
    """One row per split and scored activity found in every file ({family: forecast file}), one
    column per family, with the outcome, the learner and the new-wording flag."""
    merged = None
    for name, path in files.items():
        part = pd.read_csv(path).rename(columns={"forecast": name})
        merged = part if merged is None else merged.merge(part, on=["split", "activity_id"], validate="one_to_one")
    merged = dataset.with_new_wording(merged)
    return merged.merge(rows[["activity_id", "learner_id", "correct"]], on="activity_id", validate="many_to_one")


def average_of_logits(forecasts, weights=None):
    """The probability whose logit is the mean of the forecasts' logits, weighted if `weights` is given."""
    logits = [logit(np.clip(p, PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)) for p in forecasts]
    return expit(np.average(logits, axis=0, weights=weights))
