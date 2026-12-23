"""Common forecaster interface.

All models predict the value 24 h after each requested row (the training
target). `frame` is a time-ordered DataFrame on a complete hourly grid that
contains the feature columns (and, during training, the target columns);
`idx` are integer row positions. Models only look at rows <= each position,
so the same code is used for validation and for live forecasting.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class Forecaster:
    model_type = "base"

    def __init__(self, metric: str, target_cols: list[str], base_cols: list[str]):
        self.metric = metric
        self.target_cols = list(target_cols)
        self.base_cols = list(base_cols)
        self.feature_cols: list[str] = []

    def fit(self, frame: pd.DataFrame, train_idx: np.ndarray) -> "Forecaster":
        return self

    def predict(self, frame: pd.DataFrame, idx: np.ndarray) -> np.ndarray:  # (n, k)
        raise NotImplementedError

    # ------------------------------------------------------------ persistence
    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path / "model.joblib", compress=3)

    @staticmethod
    def load(path: Path) -> "Forecaster":
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        if meta.get("model_type") == "lstm":
            from .lstm_model import LSTMForecaster

            return LSTMForecaster.load_dir(path, meta)
        return joblib.load(path / "model.joblib")


class NaiveForecaster(Forecaster):
    """Baseline: the forecast for t+24 h is the value observed at t (24 h earlier)."""

    model_type = "naive"

    def predict(self, frame, idx):
        return frame[self.base_cols].to_numpy(dtype=float)[np.asarray(idx)]
