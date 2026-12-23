import numpy as np
import pandas as pd

from agentweather import config
from agentweather.aqi import aqi_category, sub_index, us_aqi_from_concentrations
from agentweather.features import FEATURE_COLS, process_raw
from agentweather.fusion import fuse_sources, impute


def test_aqi_breakpoints():
    assert np.isclose(sub_index([9.0], "pm2_5")[0], 50)
    assert np.isclose(sub_index([35.4], "pm2_5")[0], 100)
    assert np.isclose(sub_index([55.5], "pm2_5")[0], 151)
    assert np.isclose(sub_index([154], "pm10")[0], 100)
    assert sub_index([1000], "pm2_5")[0] == 500
    df = pd.DataFrame({"pm2_5": [40.0], "pm10": [50.0]})
    assert 101 <= us_aqi_from_concentrations(df, rolling=False).iloc[0] <= 150
    assert aqi_category(160) == "Unhealthy"


def test_fusion_averages_sources_and_circular_wind(raw_frame):
    a = raw_frame.iloc[:3].copy()
    b = a.copy()
    b["source"] = "openweather"
    a["temperature"], b["temperature"] = 20.0, 30.0
    a["wind_direction"], b["wind_direction"] = 350.0, 10.0
    fused = fuse_sources(pd.concat([a, b]))
    assert np.allclose(fused["temperature"], 25.0)
    assert np.allclose(np.minimum(fused["wind_direction"], 360 - fused["wind_direction"]), 0, atol=1e-6)
    assert (fused["n_sources"] == 2).all()


def test_imputation_strategy(raw_frame):
    fused = fuse_sources(raw_frame)
    holed = fused.copy()
    holed.iloc[100:102, holed.columns.get_loc("temperature")] = np.nan  # 2 h gap -> interpolation
    holed.iloc[300:310, holed.columns.get_loc("humidity")] = np.nan  # 10 h gap -> value 24 h earlier
    out = impute(holed)
    assert out[config.RAW_VARS].isna().sum().sum() == 0
    t = fused["temperature"].to_numpy()
    assert np.allclose(out["temperature"].iloc[100:102], np.linspace(t[99], t[102], 4)[1:3])
    assert np.allclose(out["humidity"].iloc[300:310].to_numpy(), fused["humidity"].iloc[276:286].to_numpy())
    assert out["n_imputed"].iloc[300:310].min() >= 1 and out["long_gap"].sum() == 0


def test_targets_are_observations_24h_ahead(raw_frame):
    feats, targets = process_raw(raw_frame)
    assert set(FEATURE_COLS).issubset(feats.columns)
    f = feats.set_index("ts")
    for _, row in targets.sample(20, random_state=0).iterrows():
        future = row["ts"] + 24 * 3600 * 1000
        assert np.isclose(row["t_temperature"], f.loc[future, "temperature"])
        assert np.isclose(row["t_rain"], f.loc[future, "rain_flag"])
    # the newest 24 hours have no target yet (forecasting only)
    assert len(feats) - len(targets) == 24
    assert feats["ts"].max() - targets["ts"].max() == 24 * 3600 * 1000


def test_features_do_not_leak_future(raw_frame):
    feats_a, _ = process_raw(raw_frame)
    changed = raw_frame.copy()
    cutoff = changed["ts"].quantile(0.6)
    changed.loc[changed["ts"] > cutoff, ["temperature", "aqi"]] += 50
    feats_b, _ = process_raw(changed)
    past = feats_a["ts"] <= cutoff
    cols = [c for c in FEATURE_COLS]
    assert np.allclose(feats_a.loc[past, cols].to_numpy(), feats_b.loc[past, cols].to_numpy(), equal_nan=True)
