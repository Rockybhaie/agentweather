"""Statistical model family: seasonal ARIMA (SARIMAX, statsmodels).

One SARIMAX(p,d,q)x(P,D,Q,24) per target series is fitted on the most recent
weeks of the training window. To score 24-h-ahead forecasts from *every*
origin without refitting, the fitted parameters are re-applied to the full
series with the Kalman filter and the filtered state at each origin t is
propagated 24 steps through the state-space matrices:

    y_hat(t+24 | t) = Z · T^24 · a(t|t)   (+ intercept terms)

which is exactly what `get_forecast(24)` would return from that origin, but
vectorised over all origins at once.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .. import config
from ..utils import log
from .base import Forecaster

ORDER = (1, 0, 1)
SEASONAL_ORDER = (1, 1, 1, 24)


def _model(endog, order, seasonal_order):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    return SARIMAX(endog, order=order, seasonal_order=seasonal_order, trend="n",
                   enforce_stationarity=False, enforce_invertibility=False)


class SarimaxForecaster(Forecaster):
    model_type = "sarimax"

    def __init__(self, metric, target_cols, base_cols, order=ORDER, seasonal_order=SEASONAL_ORDER,
                 fit_days: int = config.SARIMAX_FIT_DAYS):
        super().__init__(metric, target_cols, base_cols)
        self.order, self.seasonal_order, self.fit_days = order, seasonal_order, fit_days
        self.params: dict[str, np.ndarray] = {}
        self.fallback_mean: dict[str, float] = {}

    def fit(self, frame, train_idx):
        train_idx = np.asarray(train_idx)
        end = int(train_idx.max()) + 1
        start = max(0, end - self.fit_days * 24)
        for col in self.base_cols:
            y = frame[col].to_numpy(dtype=float)[start:end]
            self.fallback_mean[col] = float(np.nanmean(y)) if np.isfinite(y).any() else 0.0
            if np.nanstd(y) < 1e-9:  # constant series (e.g. no rain at all) -> nothing to fit
                self.params[col] = None
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    res = _model(y, self.order, self.seasonal_order).fit(disp=False, maxiter=60)
                    self.params[col] = np.asarray(res.params)
                except Exception as exc:  # pragma: no cover
                    log.warning("SARIMAX fit failed for %s: %s", col, exc)
                    self.params[col] = None
        return self

    def _filter_states(self, y: np.ndarray, params: np.ndarray):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = _model(y, self.order, self.seasonal_order).filter(params)
        ssm = res.model.ssm

        def first(name, ndim):  # time-invariant matrices may come back without the time axis
            m = np.asarray(ssm[name])
            return m[..., 0] if m.ndim > ndim else m

        T = first("transition", 2)
        Z = first("design", 2)
        c = first("state_intercept", 1).reshape(-1)
        d = first("obs_intercept", 1).reshape(-1)
        return res.filtered_state, T, Z, c, d

    def predict_steps(self, y: np.ndarray, params: np.ndarray, origins: np.ndarray, steps: int) -> np.ndarray:
        a, T, Z, c, d = self._filter_states(y, params)
        A = a[:, origins]
        for _ in range(steps):
            A = T @ A + c[:, None]
        return (Z @ A + d[:, None])[0]

    def predict(self, frame, idx):
        idx = np.asarray(idx)
        out = np.zeros((len(idx), len(self.base_cols)))
        end = int(idx.max()) + 1
        for j, col in enumerate(self.base_cols):
            params = self.params.get(col)
            if params is None:
                out[:, j] = self.fallback_mean.get(col, 0.0)
                continue
            y = frame[col].to_numpy(dtype=float)[:end]
            # only the last ~fit window is needed to warm up the filter
            offset = max(0, end - (self.fit_days + 14) * 24)
            y = y[offset:]
            out[:, j] = self.predict_steps(y, params, idx - offset, config.HORIZON_H)
        return out
