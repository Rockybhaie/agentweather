"""Central configuration for AgentWeather.

Every setting can be overridden with an environment variable (or a `.env` file
in the repository root). Secrets are never hard-coded.
"""
from __future__ import annotations

import os
from pathlib import Path

try:  # optional dependency: python-dotenv
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except Exception:  # pragma: no cover
    pass


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip()


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(float(_env(name, str(default))))
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------- paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(_env("AW_DATA_DIR", str(ROOT_DIR / "data")))
ARTIFACT_DIR = Path(_env("AW_ARTIFACT_DIR", str(ROOT_DIR / "artifacts")))
REPORTS_DIR = ROOT_DIR / "reports"
LOCAL_STORE_DIR = DATA_DIR / "store"
LOCAL_REGISTRY_DIR = ARTIFACT_DIR / "registry"
MODEL_CACHE_DIR = ARTIFACT_DIR / "model_cache"

# --------------------------------------------------------------------------- city
CITY_NAME = _env("CITY_NAME", "Karachi")
CITY_LAT = _env_float("CITY_LAT", 24.8607)
CITY_LON = _env_float("CITY_LON", 67.0011)
CITY_TZ = _env("CITY_TZ", "Asia/Karachi")
CITY_KEY = CITY_NAME.lower().replace(" ", "_")
# Compass sector (degrees, clockwise from start to end) from which wind blows
# off the land. For Karachi a northerly/north-easterly land wind cuts off the
# cooling sea breeze and is the classic set-up for heatwaves and dust.
LAND_WIND_SECTOR = (
    _env_float("LAND_WIND_SECTOR_START", 300.0),
    _env_float("LAND_WIND_SECTOR_END", 90.0),
)

# --------------------------------------------------------------------------- API keys
OPENWEATHER_API_KEY = _env("OPENWEATHER_API_KEY")
AQICN_TOKEN = _env("AQICN_TOKEN")
AQICN_MAX_DISTANCE_KM = _env_float("AQICN_MAX_DISTANCE_KM", 50.0)  # farther stations are not this city
GROQ_API_KEY = _env("GROQ_API_KEY")
# Groq retired the Llama 3.x models from self-serve in 2026; GPT-OSS is its production
# text line-up. If a model disappears, llm.py asks Groq for its model list and switches.
GROQ_MODEL = _env("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FALLBACK_MODEL = _env("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")
# Optional second provider (any OpenAI-compatible endpoint, e.g. OpenRouter).
ALT_LLM_BASE_URL = _env("ALT_LLM_BASE_URL")
ALT_LLM_API_KEY = _env("ALT_LLM_API_KEY")
ALT_LLM_MODEL = _env("ALT_LLM_MODEL")
LLM_TIMEOUT_S = _env_float("LLM_TIMEOUT_S", 30.0)

HOPSWORKS_API_KEY = _env("HOPSWORKS_API_KEY")
HOPSWORKS_PROJECT = _env("HOPSWORKS_PROJECT")
HOPSWORKS_HOST = _env("HOPSWORKS_HOST")  # optional; Hopsworks SaaS host when unset
HOPSWORKS_FEATURE_STORE = _env("HOPSWORKS_FEATURE_STORE")  # optional override


def hopsworks_login_kwargs() -> dict:
    """Arguments for hopsworks.login().

    GitHub Actions passes unset secrets as empty strings. The Hopsworks client
    reads HOPSWORKS_* variables itself and treats an empty HOPSWORKS_HOST as
    the host, so empty ones are removed and the host is always given
    explicitly (configured value, else the client's SaaS default).
    """
    for key in [k for k in os.environ if k.startswith("HOPSWORKS_")]:
        if not os.environ[key].strip():
            del os.environ[key]
    host = HOPSWORKS_HOST
    if not host:
        try:
            from hopsworks_common import constants

            host = constants.HOSTS.SAAS_HOST
        except Exception:  # noqa: BLE001 - layout differs across client versions
            host = "eu-west.cloud.hopsworks.ai"
    kwargs = {"api_key_value": HOPSWORKS_API_KEY, "host": host}
    if HOPSWORKS_PROJECT:
        kwargs["project"] = HOPSWORKS_PROJECT
    return kwargs

# Hugging Face Hub: a dataset repo is the feature store, a model repo the model
# registry. Repo ids default to <your HF user>/agentweather-feature-store and
# <your HF user>/agentweather-model-registry.
HF_TOKEN = _env("HF_TOKEN")
HF_NAMESPACE = _env("HF_NAMESPACE")
HF_DATASET_REPO = _env("HF_DATASET_REPO")
HF_MODEL_REPO = _env("HF_MODEL_REPO")
HF_PRIVATE = _env("HF_PRIVATE", "false").lower() == "true"
HF_LIST_TTL_S = _env_float("HF_LIST_TTL_S", 60.0)  # how long a repo file listing is reused
HF_CACHE_DIR = DATA_DIR / "hf_cache"

# Backend: Hugging Face when an HF token (or a public dataset repo) is set,
# Hopsworks when its key is set, otherwise a local parquet store with the same
# interface (offline development, tests, CI).
STORE_BACKEND = _env(
    "AW_STORE_BACKEND",
    "huggingface" if (HF_TOKEN or HF_DATASET_REPO) else ("hopsworks" if HOPSWORKS_API_KEY else "local"),
)

# Team notifications / training trigger
TEAM_WEBHOOK_URL = _env("TEAM_WEBHOOK_URL")  # Slack/Discord compatible incoming webhook
GITHUB_TOKEN = _env("GH_DISPATCH_TOKEN") or _env("GITHUB_TOKEN")
GITHUB_REPOSITORY = _env("GITHUB_REPOSITORY")
TRAINING_WORKFLOW_FILE = _env("TRAINING_WORKFLOW_FILE", "training_pipeline.yml")
DRIFT_OPEN_ISSUE = _env("AW_DRIFT_OPEN_ISSUE", "true").lower() == "true"
INLINE_RETRAIN = _env("AW_INLINE_RETRAIN", "false").lower() == "true"

# --------------------------------------------------------------------------- data
HORIZON_H = 24
BACKFILL_DAYS = _env_int("BACKFILL_DAYS", 365)
INGEST_WINDOW_H = _env_int("INGEST_WINDOW_H", 96)  # hours re-fused on every hourly run
SHORT_GAP_H = 3  # gaps up to this length are interpolated linearly
SEASONAL_GAP_H = 48  # gaps up to this length are filled from the same hour of an adjacent day

# Raw measurement schema shared by every source (NaN when a source lacks it).
RAW_VARS = [
    "temperature",  # deg C
    "humidity",  # %
    "precipitation",  # mm in the preceding hour
    "wind_speed",  # m/s
    "wind_direction",  # degrees, meteorological (direction wind blows FROM)
    "pressure",  # hPa
    "cloud_cover",  # %
    "dew_point",  # deg C
    "uv_index",  # index
    "aqi",  # US EPA AQI (0-500)
    "pm2_5",  # ug/m3
    "pm10",  # ug/m3
    "o3",  # ug/m3
    "no2",  # ug/m3
    "so2",  # ug/m3
    "co",  # ug/m3
]

# Which sources may provide each variable. Fusion averages the sources that
# report a value for an hour (circular mean for wind direction).
SOURCES = ["openmeteo", "openweather", "aqicn"]

# --------------------------------------------------------------------------- targets
# A "metric" is what the dashboard and the agents talk about. Each metric is
# backed by one or two target columns (wind direction is modelled as sin/cos).
METRICS: dict[str, dict] = {
    "aqi": {"targets": ["t_aqi"], "base": ["aqi"], "label": "Air Quality Index", "unit": "US AQI", "group": "AQI"},
    "temperature": {"targets": ["t_temperature"], "base": ["temperature"], "label": "Temperature", "unit": "°C", "group": "Temperature"},
    "precipitation": {"targets": ["t_precipitation"], "base": ["precipitation"], "label": "Precipitation", "unit": "mm/h", "group": "Precipitation"},
    "rain_probability": {"targets": ["t_rain"], "base": ["rain_flag"], "label": "Rain probability", "unit": "%", "group": "Precipitation"},
    "humidity": {"targets": ["t_humidity"], "base": ["humidity"], "label": "Relative humidity", "unit": "%", "group": "Humidity"},
    "uv_index": {"targets": ["t_uv_index"], "base": ["uv_index"], "label": "UV Index", "unit": "index", "group": "UV Index"},
    "wind_speed": {"targets": ["t_wind_speed"], "base": ["wind_speed"], "label": "Wind speed", "unit": "m/s", "group": "Wind"},
    "wind_direction": {"targets": ["t_wind_dir_sin", "t_wind_dir_cos"], "base": ["wind_dir_sin", "wind_dir_cos"], "label": "Wind direction", "unit": "°", "group": "Wind"},
}
TARGET_COLS = [t for m in METRICS.values() for t in m["targets"]]
RAIN_THRESHOLD_MM = 0.1  # an hour counts as "rainy" at or above this amount

# --------------------------------------------------------------------------- training
VAL_DAYS = _env_int("VAL_DAYS", 21)
GAP_H = HORIZON_H  # gap between train and validation so targets never overlap
LSTM_SEQ_LEN = _env_int("LSTM_SEQ_LEN", 48)
LSTM_EPOCHS = _env_int("LSTM_EPOCHS", 30)
SARIMAX_FIT_DAYS = _env_int("SARIMAX_FIT_DAYS", 42)
RANDOM_SEED = 42
MODEL_TYPES = ["naive", "sarimax", "ridge", "random_forest", "lstm"]
CHAMPION_MIN_IMPROVEMENT = _env_float("CHAMPION_MIN_IMPROVEMENT", 0.0)  # relative RMSE gain needed

# --------------------------------------------------------------------------- drift
DRIFT_LIVE_WINDOW_H = _env_int("DRIFT_LIVE_WINDOW_H", 168)
DRIFT_REFERENCE_DAYS = _env_int("DRIFT_REFERENCE_DAYS", 30)
PSI_WARN = _env_float("PSI_WARN", 0.10)
PSI_THRESHOLD = _env_float("PSI_THRESHOLD", 0.25)
# effect-size guard: PSI on a week of autocorrelated hourly data is noisy, so a
# data-drift event also needs a material mean shift (|z|); severe = |z| >= 2x its threshold
DRIFT_MIN_Z = _env_float("DRIFT_MIN_Z", 0.5)
# per-feature thresholds = this quantile of PSI/|z| on clean historical weeks (computed at training time);
# PSI_THRESHOLD and DRIFT_MIN_Z act as floors
DRIFT_CALIBRATION_QUANTILE = _env_float("DRIFT_CALIBRATION_QUANTILE", 0.95)
DATA_DRIFT_METRICS_FOR_RETRAIN = _env_int("DATA_DRIFT_METRICS_FOR_RETRAIN", 3)
MODEL_DRIFT_RATIO = _env_float("MODEL_DRIFT_RATIO", 1.5)
MODEL_DRIFT_WINDOW_H = _env_int("MODEL_DRIFT_WINDOW_H", 72)
MODEL_DRIFT_MIN_SAMPLES = _env_int("MODEL_DRIFT_MIN_SAMPLES", 12)
RETRAIN_COOLDOWN_H = _env_int("RETRAIN_COOLDOWN_H", 12)
DRIFT_FEATURES = [
    "aqi", "temperature", "precipitation", "humidity", "uv_index",
    "wind_speed", "wind_dir_sin", "wind_dir_cos", "pm2_5", "pressure",
]

# --------------------------------------------------------------------------- agents
REPORT_HOUR_LOCAL = _env_int("REPORT_HOUR_LOCAL", 7)  # daily report is due at/after this local hour
REPORT_MAX_AGE_H = _env_int("REPORT_MAX_AGE_H", 24)
STALE_FEATURES_H = _env_int("STALE_FEATURES_H", 3)

# --------------------------------------------------------------------------- feature store
# name -> (version, primary key, event time, description)
FEATURE_GROUPS: dict[str, dict] = {
    "raw_observations": {"version": 1, "pk": ["city", "source", "ts"], "event_time": "datetime",
                          "description": "Raw hourly observations per source (OpenWeather, AQICN, Open-Meteo)", "stats": False},
    "weather_features": {"version": 1, "pk": ["city", "ts"], "event_time": "datetime",
                          "description": "Fused, imputed and engineered hourly features", "stats": True},
    "weather_targets": {"version": 1, "pk": ["city", "ts"], "event_time": "datetime",
                         "description": "Targets: observations shifted 24 hours ahead", "stats": False},
    "forecast_ledger": {"version": 1, "pk": ["run_id", "metric", "target_ts"], "event_time": "run_time",
                         "description": "Forecast Ledger: every model forecast (time, metric, forecast)", "stats": False},
    "ledger_runs": {"version": 1, "pk": ["run_id"], "event_time": "run_time",
                     "description": "Forecast Ledger run records: shared LangGraph state persisted between runs", "stats": False},
    "alerts": {"version": 1, "pk": ["alert_id"], "event_time": "issued_at",
                "description": "Hazard alerts written by the Alert Agent", "stats": False},
    "weather_reports": {"version": 1, "pk": ["report_id"], "event_time": "issued_at",
                         "description": "News-style weather reports written by the Weather Report Agent", "stats": False},
    "agent_call_log": {"version": 1, "pk": ["call_id"], "event_time": "called_at",
                        "description": "Every LLM call: prompt, response, latency and status", "stats": False},
    "agent_failure_log": {"version": 1, "pk": ["call_id"], "event_time": "called_at",
                           "description": "Failed LLM calls", "stats": False},
    "agent_decisions": {"version": 1, "pk": ["decision_id"], "event_time": "decided_at",
                         "description": "Every agent decision", "stats": False},
    "drift_log": {"version": 1, "pk": ["event_id"], "event_time": "detected_at",
                   "description": "Drift events: time, metric, drift type, score, threshold, action", "stats": False},
    "drift_metrics": {"version": 1, "pk": ["check_id", "metric", "drift_type"], "event_time": "checked_at",
                       "description": "Every drift score computed by the Drift Agent", "stats": False},
    "drift_reference": {"version": 1, "pk": ["train_run_id", "feature"], "event_time": "created_at",
                         "description": "Training-feature distributions used as the data-drift reference", "stats": False},
    "model_evaluations": {"version": 1, "pk": ["train_run_id", "metric", "model_type"], "event_time": "trained_at",
                           "description": "Validation RMSE/MAE/R2 of every model and the naive baseline", "stats": False},
    "training_runs": {"version": 1, "pk": ["train_run_id", "metric"], "event_time": "trained_at",
                       "description": "Champion/challenger decision per metric for each training run", "stats": False},
    "shap_importance": {"version": 1, "pk": ["train_run_id", "model_type", "target", "feature"], "event_time": "created_at",
                         "description": "Global SHAP importance (mean |SHAP|)", "stats": False},
    "shap_samples": {"version": 1, "pk": ["train_run_id", "target", "row_id", "feature"], "event_time": "created_at",
                      "description": "Per-row SHAP values for beeswarm plots", "stats": False},
    "lime_explanations": {"version": 1, "pk": ["train_run_id", "target", "feature_rule"], "event_time": "created_at",
                           "description": "LIME explanation of the most recent forecast row", "stats": False},
    "validation_predictions": {"version": 1, "pk": ["train_run_id", "metric", "ts"], "event_time": "datetime",
                                "description": "Champion validation predictions (used to score alert quality)", "stats": False},
    "agent_evaluation": {"version": 1, "pk": ["eval_id", "section", "item"], "event_time": "evaluated_at",
                          "description": "Agent performance: alert quality, drift detection, LLM failures", "stats": False},
}
