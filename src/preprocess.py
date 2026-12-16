"""Sensor-data cleaning steps, written as scikit-learn transformers.

Every step learns its decisions (which columns to drop, median values) from the
TRAINING data only, then applies them unchanged to the test data. That keeps
information from future runs from leaking into the model.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class DropSparseColumns(BaseEstimator, TransformerMixin):
    """Drop sensors missing in more than `max_missing` of runs."""

    def __init__(self, max_missing=0.5):
        self.max_missing = max_missing

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.keep_ = X.columns[X.isna().mean() <= self.max_missing]
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.keep_]


class DropLowVariance(BaseEstimator, TransformerMixin):
    """Drop sensors that are constant (or nearly) across training runs."""

    def __init__(self, min_unique=2, min_std=1e-8):
        self.min_unique = min_unique
        self.min_std = min_std

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        ok = (X.nunique(dropna=True) >= self.min_unique) & (X.std(skipna=True) > self.min_std)
        self.keep_ = X.columns[ok]
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.keep_]


class MedianImpute(BaseEstimator, TransformerMixin):
    """Fill missing readings with the training median of that sensor."""

    def fit(self, X, y=None):
        self.medians_ = pd.DataFrame(X).median()
        return self

    def transform(self, X):
        return pd.DataFrame(X).fillna(self.medians_)


class DropCorrelated(BaseEstimator, TransformerMixin):
    """Drop one sensor from each pair with |Pearson r| above `threshold`.

    Many SECOM channels are near-duplicates; removing them makes linear models
    stable and feature importances easier to read.
    """

    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        corr = X.corr().abs().to_numpy()
        upper = np.triu(corr, k=1)
        drop = {X.columns[j] for i, j in zip(*np.where(upper > self.threshold))}
        self.keep_ = [c for c in X.columns if c not in drop]
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.keep_]
