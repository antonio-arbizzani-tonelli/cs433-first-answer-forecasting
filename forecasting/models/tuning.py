"""Tuning inside one outer fold (protocol sections 7 and 8).

A family is a function forecast(split, setting) -> probabilities of the split's scored rows. A
setting's inner loss is the log loss on the new-wording answers of the outer fold's 4 inner splits,
pooled. Grids list every setting's values simplest first; among settings within SETTING_TIE_TOLERANCE of
the lowest loss, the first in grid order wins. A numeric setting chosen at an edge of its grid is
widened one step on that side, and the search runs again, at most MAX_GRID_WIDENINGS times per
setting. A setting that cannot change the forecast (`matters` is false, for example the text
settings when the input set has no text) is neither searched nor widened."""

import itertools

from analysis_settings import LOWEST_WIDENED_COUNT, MAX_GRID_WIDENINGS, SETTING_TIE_TOLERANCE
from forecasting.data import dataset
from forecasting.evaluation.scores import answer_log_loss


def setting_key(setting):
    return tuple(sorted(setting.items()))


def always(name, setting):
    return True


def first_lowest(candidates, losses):
    """The first candidate within SETTING_TIE_TOLERANCE of the lowest loss."""
    lowest = min(losses)
    return next(candidate for candidate, loss in zip(candidates, losses) if loss <= lowest + SETTING_TIE_TOLERANCE)


def widened_value(values, name, side):
    """The next value beyond an edge, continuing the ratio of the last two values on that side."""
    edge, neighbour = (values[0], values[1]) if side == "low" else (values[-1], values[-2])
    value = float(f"{edge * edge / neighbour:.3g}")
    if isinstance(edge, int):
        value = int(round(value))
        if value < LOWEST_WIDENED_COUNT.get(name, 1) or value in values:
            return None
    return value


def is_widenable(values):
    return len(values) > 1 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)


class SettingSearch:
    """The search of one family inside one outer fold; every forecast it makes is kept."""

    def __init__(self, forecast, rows, splits, matters=always):
        self.forecast, self.splits, self.matters = forecast, splits, matters
        self.correct = rows["correct"].to_numpy(dtype=float)
        self.new = {name: dataset.new_wording_rows(name, rows["activity_id"]) for name, _, _ in splits}
        self.forecasts, self.losses = {}, {}

    def evaluate(self, candidates):
        """The inner loss of every candidate setting; each split is visited once for all candidates."""
        missing = [c for c in candidates if setting_key(c) not in self.losses]
        for split in self.splits:
            for candidate in missing:
                self.forecasts.setdefault(setting_key(candidate), {})[split[0]] = self.forecast(split, candidate)
        for candidate in missing:
            total, answers = 0.0, 0
            for name, _, scored in self.splits:
                new = self.new[name][scored]
                forecast = self.forecasts[setting_key(candidate)][name]
                total += answer_log_loss(self.correct[scored][new], forecast[new]).sum()
                answers += new.sum()
            self.losses[setting_key(candidate)] = total / answers
        return [self.losses[setting_key(c)] for c in candidates]

    def grid_search(self, grid):
        candidates = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
        return first_lowest(candidates, self.evaluate(candidates))

    def coordinate_search(self, grid, order, start, passes):
        """One setting (or a tuple of settings searched together) at a time, the others fixed."""
        current = dict(start)
        for _ in range(passes):
            for names in order:
                names = names if isinstance(names, tuple) else (names,)
                if not self.matters(names[0], current):
                    continue
                candidates = [{**current, **dict(zip(names, values))}
                              for values in itertools.product(*(grid[name] for name in names))]
                current = first_lowest(candidates, self.evaluate(candidates))
        return current


def tune(search, grid, run):
    """Run the search, widen the grid at the edges it chose, run again; return the setting, the
    final grid and the number of widenings per setting."""
    grid = {name: list(values) for name, values in grid.items()}
    widenings = {}
    while True:
        chosen = run(search, grid)
        widened = False
        for name, values in grid.items():
            if (not is_widenable(values) or not search.matters(name, chosen)
                    or widenings.get(name, 0) >= MAX_GRID_WIDENINGS):
                continue
            side = "low" if chosen[name] == values[0] else "high" if chosen[name] == values[-1] else None
            value = widened_value(values, name, side) if side else None
            if value is not None:
                if side == "low":
                    values.insert(0, value)
                else:
                    values.append(value)
                widenings[name] = widenings.get(name, 0) + 1
                widened = True
        if not widened:
            return chosen, grid, widenings


def inner_loss_table(search):
    """Every evaluated setting with its inner loss, lowest first."""
    return sorted(([dict(key), float(loss)] for key, loss in search.losses.items()), key=lambda item: item[1])
