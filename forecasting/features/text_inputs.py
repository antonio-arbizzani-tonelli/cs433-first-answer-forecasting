"""Block T of protocol section 4: one representation of the displayed exercise.

The fields are the whole exercise, the stem, the context and the options. The options field is
the mean of the option vectors (for fill-in-the-blank, the mean over blanks of the mean of each
blank's options), rescaled to unit length. The lists of categorization, sequencing and matching
exercises appear in the whole exercise only. A missing context or options field gets zeros.

Per split, each dimension of a field's vectors is standardized on the fitting rows (the frozen Qwen
vectors are not normalized and a few of their dimensions are much larger than the others), then
the field is reduced to its principal components, which are standardized too. TF-IDF (word
1-2-grams) is fitted on the fitting rows as well and reduced by a truncated SVD."""

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis_settings import SEED, TFIDF
from forecasting import paths
from forecasting.features.text_utils import option_groups, text_hash

FIELDS_OF_TEXT_CHOICE = {"whole_exercise": ("whole_exercise",), "stem": ("stem",),
                         "three_fields": ("stem", "context", "options")}


def field_texts(rows, texts):
    """For every row: whole text, stem, context (or None) and the list of option groups."""
    fields = [texts[activity] for activity in rows["activity_id"]]
    return {
        "whole_exercise": [f["whole_text"] for f in fields],
        "stem": [f["stem"] for f in fields],
        "context": [f["context"] or None for f in fields],
        "options": [option_groups(f) for f in fields],
    }


def field_vectors(encoder, fields):
    """Row-aligned vectors of each field for a stored encoder, with a presence mask."""
    with np.load(paths.TEXT_VECTORS / f"{encoder}.npz", allow_pickle=False) as stored:
        position = {key: i for i, key in enumerate(stored["text_sha256"].tolist())}
        vectors = stored["vectors"]

    def lookup(text):
        return vectors[position[text_hash(text)]]

    width = vectors.shape[1]
    out = {name: (np.stack([lookup(t) for t in fields[name]]), np.ones(len(fields[name]), bool))
           for name in ("whole_exercise", "stem")}
    context = np.zeros((len(fields["context"]), width), np.float32)
    present = np.array([t is not None for t in fields["context"]])
    context[present] = np.stack([lookup(t) for t in fields["context"] if t is not None])
    out["context"] = (context, present)
    options = np.zeros_like(context)
    present = np.array([bool(groups) for groups in fields["options"]])
    for row in np.flatnonzero(present):
        pooled = np.mean([np.mean([lookup(t) for t in group], axis=0) for group in fields["options"][row]], axis=0)
        options[row] = pooled / np.linalg.norm(pooled)
    out["options"] = (options, present)
    return out


def option_documents(fields):
    return ["\n".join(t for group in groups for t in group) for groups in fields["options"]]


class TextBlock:
    """The text inputs of all rows for one encoder and one choice of fields."""

    def __init__(self, rows, texts, encoder, field_choice):
        self.encoder, self.names = encoder, FIELDS_OF_TEXT_CHOICE[field_choice]
        fields = field_texts(rows, texts)
        if encoder == "tfidf":
            documents = {"whole_exercise": fields["whole_exercise"], "stem": fields["stem"],
                         "context": [t or "" for t in fields["context"]], "options": option_documents(fields)}
            self.fields = {name: (np.array(documents[name], dtype=object), np.array([bool(d) for d in documents[name]]))
                           for name in self.names}
        else:
            stored = field_vectors(encoder, fields)
            self.fields = {name: stored[name] for name in self.names}

    def inputs(self, fitting, components):
        """Standardized components of every field, fitted on the fitting rows (a boolean mask)."""
        columns = []
        for values, present in self.fields.values():
            fit = fitting & present
            if self.encoder == "tfidf":
                reduction_steps = [TfidfVectorizer(**TFIDF), TruncatedSVD(components, random_state=SEED)]
            else:
                reduction_steps = [StandardScaler(), PCA(components, random_state=SEED)]
            reducer = make_pipeline(*reduction_steps, StandardScaler()).fit(values[fit])
            reduced = np.zeros((len(present), components))
            reduced[present] = reducer.transform(values[present])
            columns.append(reduced)
        return np.hstack(columns)
