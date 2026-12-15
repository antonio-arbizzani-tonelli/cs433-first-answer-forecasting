"""The five input blocks of protocol section 4, fitted per split and per setting.

A setting names the input set and the text and neighbour settings of section 7 (text_encoder,
text_fields, components_per_field, neighbours_k, neighbour_weight_power). A split is
(name, fitting rows, scored rows); the fitted blocks of a split are kept, since the tuning asks
for the same split many times."""

import numpy as np
import pandas as pd

from analysis_settings import RETRIEVAL_ENCODER
from forecasting.features.history import history_summaries
from forecasting.features.lessons import lesson_features
from forecasting.features.other_learners import neighbour_outcomes
from forecasting.features.preprocessing import category_inputs, numeric_inputs
from forecasting.features.structure import RELEASE_CATEGORIES, RELEASE_NUMBERS, simple_quantities
from forecasting.features.text_inputs import TextBlock, field_texts, field_vectors

# The letter of each block, used in the names of input sets ("H+S+T") and of the fitted blocks.
BLOCK_LETTERS = {"history": "H", "structure": "S", "text": "T", "other_learners": "R", "lessons": "L"}


def input_set_name(input_set):
    """("history", "structure") -> "H+S"."""
    return "+".join(BLOCK_LETTERS[block] for block in input_set)


class InputBlocks:
    """The blocks of all rows of one table, in learner then submission order: the development rows, or
    the development and test rows together in the test steps."""

    def __init__(self, rows, texts):
        self.rows, self.texts = rows, texts
        self.correct = rows["correct"].to_numpy(dtype=float)
        self.learners = rows["learner_id"].to_numpy()
        release = rows[list(RELEASE_NUMBERS)].astype(float).reset_index(drop=True)
        self.unfitted = {"H": history_summaries(rows),
                         "S": pd.concat([release, simple_quantities(rows, texts)], axis=1),
                         "L": lesson_features(rows, texts)}
        self.stems = field_vectors(RETRIEVAL_ENCODER, field_texts(rows, texts))["stem"][0].astype(float)
        self.text_blocks, self.fitted = {}, {}

    def text_block(self, encoder, fields):
        if (encoder, fields) not in self.text_blocks:
            self.text_blocks[encoder, fields] = TextBlock(self.rows, self.texts, encoder, fields)
        return self.text_blocks[encoder, fields]

    def block(self, letter, split, setting):
        """One block of every row, its transformations fitted on the split's fitting rows."""
        name, fitting, _ = split
        if letter == "T":
            key = (name, letter, setting["text_encoder"], setting["text_fields"], setting["components_per_field"])
        elif letter == "R":
            key = (name, letter, setting["neighbours_k"], setting["neighbour_weight_power"])
        else:
            key = (name, letter)
        if key not in self.fitted:
            self.fitted[key] = self.fit_block(letter, fitting, setting)
        return self.fitted[key]

    def fit_block(self, letter, fitting, setting):
        """The input matrix of block `letter` for every row, its transformations fitted on the fitting rows only."""
        if letter == "S":
            return np.hstack([category_inputs(self.rows[list(RELEASE_CATEGORIES)], fitting),
                              numeric_inputs(self.unfitted["S"], fitting)])
        if letter == "T":
            text = self.text_block(setting["text_encoder"], setting["text_fields"])
            return text.inputs(fitting, setting["components_per_field"])
        if letter == "R":
            return numeric_inputs(self.neighbour_table(fitting, setting), fitting)
        return numeric_inputs(self.unfitted[letter], fitting)

    def neighbour_table(self, fitting, setting, levels=None):
        """Block R before scaling: how the fitting learners did on the most similar stems."""
        return neighbour_outcomes(self.stems, self.learners, self.correct, fitting,
                                  setting["neighbours_k"], setting["neighbour_weight_power"], levels)

    def inputs(self, split, setting):
        """The input matrix of the setting's input set."""
        return np.hstack([self.block(BLOCK_LETTERS[block], split, setting) for block in setting["input_set"]])
