"""The reference and main models of the report study (docs/REPORT_STUDY_PROTOCOL.md, section 3), the
forecast files of the large language model.

The models tuned locally are families of forecasting/models/families.py. DKT is averaged over
three seeds. The large language model runs on a GPU; its forecasts of every setting come back as one
table, read here as a family whose forecast is a lookup."""

import pandas as pd

from analysis_settings import DKT_SEEDS, LARGE_LANGUAGE_MODEL_GRID
from forecasting import paths
from forecasting.models.families import NAMES as FAMILY_NAMES, average_of_logits, make_family, tune_on_splits
from forecasting.models.tuning import SettingSearch, inner_loss_table, setting_key

NAMES = {**FAMILY_NAMES, "base_rate": "Base rate", "dkt": "DKT, one seed", "dkt_three_seeds": "DKT, three seeds",
         "language_model": "Language model", "language_model_second_seed": "Language model, second seed",
         "language_model_two_seeds": "Language model, two seeds"}
# The search file of a report model: DKT averaged over three seeds is tuned as DKT with one seed.
SEARCH_OF = {"dkt_three_seeds": "dkt"}


def search_name(name):
    """The name under which a report model's search is saved (steps 5 and 6)."""
    return SEARCH_OF.get(name, name)


# The families tuned locally, in this order: DKT takes the logistic's text settings.
REPORT_MODELS_TUNED_HERE = ("very_basic_baselines", "bkt", "rasch", "afm", "pfa", "logistic", "dkt")

# The language model's forecasts, written from its GPU runs by report_study/large_language_model/import_forecasts.py:
# every setting on the 25 development splits, then the controls and the test.
LANGUAGE_MODEL_FORECASTS = paths.REPORT_STUDY_FORECASTS / "language_model"
# every_setting: split, activity_id, context_tokens, learning_rate, forecast
LANGUAGE_MODEL_SETTINGS = LANGUAGE_MODEL_FORECASTS / "every_setting.csv.gz"
# controls (outer splits, chosen setting; control: zero_shot, shuffled_texts, second_seed or fitting_rows): split, activity_id, control, forecast
LANGUAGE_MODEL_CONTROLS = LANGUAGE_MODEL_FORECASTS / "controls.csv.gz"
# test (final setting, fitted on every development learner): activity_id, forecast
LANGUAGE_MODEL_TEST = LANGUAGE_MODEL_FORECASTS / "test.csv.gz"
# the same fit with the second seed: activity_id, forecast
LANGUAGE_MODEL_TEST_SECOND_SEED = LANGUAGE_MODEL_FORECASTS / "test_second_seed.csv.gz"
LANGUAGE_MODEL_SETTING_NAMES = tuple(LARGE_LANGUAGE_MODEL_GRID)


class LanguageModelForecasts:
    """forecast(split, setting) read from the language model's table of every setting (by default, its file)."""

    def __init__(self, rows, table=None):
        table = pd.read_csv(LANGUAGE_MODEL_SETTINGS) if table is None else table
        self.activities = rows["activity_id"].to_numpy()
        self.by_key = {key: part for key, part in table.groupby(["split", *LANGUAGE_MODEL_SETTING_NAMES])}
        self.grid = {name: sorted(table[name].unique().tolist(), key=self.simplest_first(name))
                     for name in LANGUAGE_MODEL_SETTING_NAMES}

    @staticmethod
    def simplest_first(name):
        """The order of the grid in analysis_settings.py; a value added there later goes last."""
        order = list(LARGE_LANGUAGE_MODEL_GRID[name])
        return lambda value: order.index(value) if value in order else len(order)

    def forecast(self, split, setting):
        name, _, scored = split
        part = self.by_key[(name, *(setting[key] for key in LANGUAGE_MODEL_SETTING_NAMES))]
        by_activity = pd.Series(part["forecast"].to_numpy(), index=part["activity_id"])
        return by_activity.loc[self.activities[scored]].to_numpy()


def make_report_family(name, rows, blocks):
    """The model's family: the language model's lookup, or a family of the two studies."""
    return LanguageModelForecasts(rows) if name == "language_model" else make_family(name, rows, blocks)


def tune_report_model(name, family, rows, splits, logistic_choice=None):
    """Choose the model's setting on these splits, as tune_on_splits does. The language model chooses
    among the settings its GPU runs forecast, and nothing is widened: new settings need new runs."""
    if name != "language_model":
        return tune_on_splits(name, family, rows, splits, logistic_choice)
    search = SettingSearch(family.forecast, rows, splits)
    chosen = search.grid_search(family.grid)
    table = inner_loss_table(search)
    record = {"chosen": chosen, "inner_log_loss_on_new_wording": search.losses[setting_key(chosen)], "widenings": {},
              "final_grid": family.grid, "settings_evaluated": len(table), "inner_losses": table}
    return search, chosen, record


def dkt_three_seeds(rows, blocks, split, setting, first_seed_forecast):
    """DKT's forecast averaged over its three seeds, given the forecast of the first one."""
    others = [make_family("dkt", rows, blocks, seed).forecast(split, setting) for seed in DKT_SEEDS[1:]]
    return average_of_logits([first_seed_forecast, *others])


