"""Hugging Face Hub backend: feature store and model registry against a fake hub."""
import json

import pandas as pd

from agentweather import config
from agentweather.registry import HuggingFaceRegistry
from agentweather.store import HuggingFaceStore
from tests.fake_hub import FakeHubRepo


def _rows(start, hours, value=1.0):
    t = pd.date_range(start, periods=hours, freq="h")
    return pd.DataFrame({"city": "karachi", "source": "openmeteo", "ts": t.astype("int64") // 10**9,
                         "datetime": t, "temperature": value})


def test_store_partitions_by_month_and_upserts(tmp_path):
    hub = FakeHubRepo(tmp_path / "hub")
    store = HuggingFaceStore(repo=hub)
    store.insert("raw_observations", _rows("2026-11-30 20:00", 10))  # spans November and December
    store.flush()

    _, files = hub.snapshot()
    assert files == ["feature_store/raw_observations_v1/2026-11.parquet",
                     "feature_store/raw_observations_v1/2026-12.parquet"]
    assert len(hub.commits) == 1  # one commit per flush

    # a fresh process sees the committed data
    fresh = HuggingFaceStore(repo=hub)
    assert len(fresh.read("raw_observations")) == 10
    dec = fresh.read("raw_observations", since=pd.Timestamp("2026-12-01"))
    assert len(dec) == 6 and dec["datetime"].min() >= pd.Timestamp("2026-12-01")

    # upsert by primary key: the same hours with new values replace the old rows
    fresh.insert("raw_observations", _rows("2026-12-01 00:00", 6, value=9.0))
    fresh.flush()
    final = HuggingFaceStore(repo=hub).read("raw_observations")
    assert len(final) == 10
    assert (final.loc[final["datetime"] >= "2026-12-01", "temperature"] == 9.0).all()
    assert len(hub.commits) == 2


def test_store_retries_when_another_job_commits_first(tmp_path):
    hub = FakeHubRepo(tmp_path / "hub")
    store = HuggingFaceStore(repo=hub)
    store.insert("raw_observations", _rows("2026-12-01", 3))
    store.flush()
    hub.conflicts_to_raise = 1  # another writer commits between our read and our commit
    store.insert("alerts", pd.DataFrame({"alert_id": ["a1"], "issued_at": [pd.Timestamp("2026-12-02")],
                                         "metric": ["aqi"]}))
    store.flush()
    _, files = hub.snapshot()
    assert "other_writer.txt" in files  # the other job's commit is kept
    assert "feature_store/alerts_v1/2026-12.parquet" in files
    assert len(HuggingFaceStore(repo=hub).read("raw_observations")) == 3


def test_store_squash_keeps_data(tmp_path):
    hub = FakeHubRepo(tmp_path / "hub")
    store = HuggingFaceStore(repo=hub)
    for day in range(1, 4):
        store.insert("raw_observations", _rows(f"2026-12-0{day}", 2))
        store.flush()
    assert len(hub.commits) == 3
    store.squash_history()
    assert len(hub.commits) == 1
    assert len(HuggingFaceStore(repo=hub).read("raw_observations")) == 6


def test_registry_versions_champion_and_model_card(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_CACHE_DIR", tmp_path / "cache")
    hub = FakeHubRepo(tmp_path / "hub", repo_id="tester/agentweather-model-registry")
    reg = HuggingFaceRegistry(repo=hub)
    name = "agentweather_aqi"
    assert reg.get_champion(name) is None

    for v, rmse in ((1, 25.0), (2, 20.0)):
        model_dir = tmp_path / f"model{v}"
        (model_dir / "weights").mkdir(parents=True)
        (model_dir / "meta.json").write_text(json.dumps({"model_type": "ridge", "val_rmse": rmse}))
        (model_dir / "weights" / "w.bin").write_bytes(b"\x00\x01")
        got = reg.register(name, model_dir, {"val_rmse": rmse, "val_mae": rmse / 2, "val_r2": 0.5,
                                             "naive_rmse": 29.0}, f"aqi: ridge 24h-ahead forecaster (run {v})")
        assert got == v

    version, path, meta = HuggingFaceRegistry(repo=hub).get_champion(name)
    assert version == 2 and meta["val_rmse"] == 20.0
    assert (path / "weights" / "w.bin").read_bytes() == b"\x00\x01"

    _, files = hub.snapshot()
    index = json.loads(hub.download("registry.json", None).read_text())
    assert [e["version"] for e in index[name]] == [1, 2]
    card = hub.download("README.md", None).read_text(encoding="utf-8")
    assert "| agentweather_aqi | v2 | ridge | 20 | 29 |" in card
