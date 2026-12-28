"""Test isolation: a temporary local feature store / registry and no API keys."""
import os
import sys
import tempfile
from pathlib import Path

_TMP = tempfile.mkdtemp(prefix="agentweather_tests_")
os.environ.update({
    "AW_STORE_BACKEND": "local",
    "AW_DATA_DIR": os.path.join(_TMP, "data"),
    "AW_ARTIFACT_DIR": os.path.join(_TMP, "artifacts"),
    "LSTM_EPOCHS": "2",
    "SARIMAX_FIT_DAYS": "10",
})
for key in ("GROQ_API_KEY", "ALT_LLM_API_KEY", "HOPSWORKS_API_KEY", "HF_TOKEN", "HF_DATASET_REPO", "OPENWEATHER_API_KEY", "AQICN_TOKEN",
            "GITHUB_TOKEN", "GH_DISPATCH_TOKEN", "GITHUB_OUTPUT", "GITHUB_ACTIONS", "TEAM_WEBHOOK_URL"):
    os.environ[key] = ""

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402


def synthetic_raw(days: int = 50, seed: int = 0, end=None) -> pd.DataFrame:
    """Plausible hourly weather/air-quality with daily cycles, ending now."""
    from agentweather import config
    from agentweather.sources import to_raw_schema

    rng = np.random.default_rng(seed)
    end = pd.Timestamp.now(tz="UTC").floor("h") if end is None else end
    t = pd.date_range(end - pd.Timedelta(days=days), end, freq="h", tz="UTC")
    h = (t.hour + 5) % 24
    n = len(t)
    diurnal = np.sin(2 * np.pi * (h - 9) / 24)
    temp = 26 + 5 * diurnal + rng.normal(0, 0.7, n)
    hum = np.clip(65 - 18 * diurnal + rng.normal(0, 4, n), 5, 100)
    rain = np.where(rng.random(n) < 0.04, rng.gamma(1.0, 1.5, n), 0.0)
    pm25 = np.clip(35 + 10 * np.sin(2 * np.pi * np.arange(n) / (24 * 7)) + rng.normal(0, 4, n), 1, None)
    df = pd.DataFrame({
        "datetime": t, "temperature": temp, "humidity": hum, "precipitation": rain,
        "wind_speed": np.clip(3 + 1.5 * diurnal + rng.normal(0, 0.5, n), 0, None),
        "wind_direction": (240 + 40 * diurnal + rng.normal(0, 15, n)) % 360,
        "pressure": 1010 + rng.normal(0, 2, n), "cloud_cover": np.clip(rng.normal(30, 20, n), 0, 100),
        "dew_point": temp - (100 - hum) / 5, "uv_index": np.clip(9 * np.sin(np.pi * (h - 6) / 12), 0, None),
        "aqi": 60 + 1.5 * pm25 + rng.normal(0, 3, n), "pm2_5": pm25, "pm10": pm25 * 2.2,
        "o3": 60 + 20 * diurnal, "no2": 20 + rng.normal(0, 3, n), "so2": 8 + rng.normal(0, 1, n),
        "co": 400 + rng.normal(0, 30, n),
    })
    return to_raw_schema(df, "openmeteo")


@pytest.fixture
def raw_frame():
    return synthetic_raw()


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: end-to-end tests")
    _ = config
