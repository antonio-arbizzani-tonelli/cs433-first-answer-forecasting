"""Which scored exercises have new wording, for one split into fitting and scored learners.

An exercise has new wording when its text has character 3-5-gram cosine similarity below
NEW_WORDING_MAX_SIMILARITY (analysis_settings.py)
with every exercise answered by the fitting learners and with every earlier exercise of the same
learner. Texts are compared after Unicode normalization, lower-casing and whitespace collapsing.
Only texts are read, never an outcome."""

import unicodedata

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from analysis_settings import NEW_WORDING_HASHED_FEATURES, NEW_WORDING_MAX_SIMILARITY, NEW_WORDING_NGRAMS

TEXTS_PER_BATCH = 256  # rows of the similarity matrix computed at once


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


class WordingIndex:
    """Character n-gram vectors of every distinct exercise text, built once."""

    def __init__(self, texts):
        normalized = [normalize(text) for text in texts]
        self.distinct, self.text_of_row = np.unique(normalized, return_inverse=True)
        vectors = HashingVectorizer(analyzer="char_wb", ngram_range=NEW_WORDING_NGRAMS,
                                    n_features=NEW_WORDING_HASHED_FEATURES,
                                    alternate_sign=False, binary=True).transform(self.distinct)
        self.vectors = vectors
        transposed = vectors.T.tocsc()
        # For every distinct text, the distinct texts at NEW_WORDING_MAX_SIMILARITY or more (itself included).
        self.close_texts = []
        for start in range(0, len(self.distinct), TEXTS_PER_BATCH):
            cosines = (vectors[start:start + TEXTS_PER_BATCH] @ transposed).toarray()
            self.close_texts.extend(np.flatnonzero(row >= NEW_WORDING_MAX_SIMILARITY) for row in cosines)

    def new_wording(self, fitting_rows, scored_rows, earlier_rows):
        """Boolean per scored row. `earlier_rows[row]` lists the rows the learner answered before."""
        seen_in_fitting = np.zeros(len(self.distinct), dtype=bool)
        seen_in_fitting[self.text_of_row[fitting_rows]] = True
        result = np.zeros(len(scored_rows), dtype=bool)
        for i, row in enumerate(scored_rows):
            close = self.close_texts[self.text_of_row[row]]
            result[i] = (not seen_in_fitting[close].any()
                         and not np.isin(self.text_of_row[earlier_rows[row]], close).any())
        return result

    def highest_similarity(self, fitting_rows, scored_rows, earlier_rows):
        """Per scored row, the highest similarity of its text with a text answered by the fitting
        learners or earlier by the same learner: new wording is this value below NEW_WORDING_MAX_SIMILARITY."""
        scored_texts, position = np.unique(self.text_of_row[scored_rows], return_inverse=True)
        cosines = (self.vectors[scored_texts] @ self.vectors.T).toarray()
        with_fitting = cosines[:, np.unique(self.text_of_row[fitting_rows])].max(axis=1)
        result = with_fitting[position]
        for i, row in enumerate(scored_rows):
            earlier = self.text_of_row[earlier_rows[row]]
            if len(earlier):
                result[i] = max(result[i], cosines[position[i], earlier].max())
        return result
