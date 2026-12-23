"""Classical ML family: Ridge regression and Random Forest (scikit-learn)."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .. import config
from ..features import FEATURE_COLS
from .base import Forecaster


class _TabularForecaster(Forecaster):
    def __init__(self, metric, target_cols, base_cols):
        super().__init__(metric, target_cols, base_cols)
        self.models = {}
        self.feature_cols = list(FEATURE_COLS)

    def _make(self):  # pragma: no cover
        raise NotImplementedError

    def fit(self, frame, train_idx):
        self.feature_cols = [c for c in FEATURE_COLS if c in frame.columns]
        X = frame[self.feature_cols].to_numpy(dtype=float)[train_idx]
        for col in self.target_cols:
            y = frame[col].to_numpy(dtype=float)[train_idx]
            ok = np.isfinite(y)
            self.models[col] = self._make().fit(X[ok], y[ok])
        return self

    def predict(self, frame, idx):
        X = frame[self.feature_cols].to_numpy(dtype=float)[np.asarray(idx)]
        return np.column_stack([self.models[c].predict(X) for c in self.target_cols])


class RidgeForecaster(_TabularForecaster):
    model_type = "ridge"

    def _make(self):
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-2, 3, 12))),
        ])


class RandomForestForecaster(_TabularForecaster):
    model_type = "random_forest"

    def _make(self):
        return RandomForestRegressor(n_estimators=150, max_depth=14, min_samples_leaf=4, max_features=0.4,
                                     n_jobs=-1, random_state=config.RANDOM_SEED)
