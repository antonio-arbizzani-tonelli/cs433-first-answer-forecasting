"""Transformations of protocol section 4, always fitted on the fitting rows of a split only."""

from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from analysis_settings import ONE_HOT_MIN_COUNT


def numeric_inputs(frame, fitting):
    """Median imputation with missing-value indicators, then standardization."""
    transform = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                              StandardScaler())
    return transform.fit(frame[fitting]).transform(frame)


def category_inputs(frame, fitting):
    """One-hot encoding; values seen fewer than ONE_HOT_MIN_COUNT times share one column."""
    encoder = OneHotEncoder(min_frequency=ONE_HOT_MIN_COUNT, handle_unknown="infrequent_if_exist", sparse_output=False)
    return encoder.fit(frame[fitting].astype(str)).transform(frame.astype(str))
