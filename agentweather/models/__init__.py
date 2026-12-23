"""Model families: naive baseline, SARIMAX (statistical), Ridge & Random Forest
(classical ML) and LSTM (deep learning)."""
from .base import Forecaster, NaiveForecaster
from .sarimax_model import SarimaxForecaster
from .sklearn_models import RandomForestForecaster, RidgeForecaster

MODEL_FAMILIES = {
    "naive": "baseline",
    "sarimax": "statistical",
    "ridge": "classical ML",
    "random_forest": "classical ML",
    "lstm": "deep learning",
}


def load_forecaster(path):
    return Forecaster.load(path)


__all__ = ["Forecaster", "NaiveForecaster", "SarimaxForecaster", "RidgeForecaster", "RandomForestForecaster",
           "MODEL_FAMILIES", "load_forecaster"]
