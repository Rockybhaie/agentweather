"""Deep-learning family: a multi-output LSTM (PyTorch).

Input: the last `LSTM_SEQ_LEN` hours of a compact, standardised feature set.
Output: all target columns at once (t + 24 h), learned as a *residual* on top
of the current value (y(t+24) - y(t)), so the network models the change and
the persistence signal never has to be re-learned. One network is trained per
training run and shared by every metric (each metric's registry entry stores
the network plus the indices of its output columns).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .. import config
from ..features import LSTM_FEATURES
from ..utils import log
from .base import Forecaster


def _torch():
    import torch

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return torch


def _build_net(n_in: int, n_out: int, hidden: int = 64):
    torch = _torch()
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_in, hidden, num_layers=2, batch_first=True, dropout=0.2)
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out))

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    return Net()


class LSTMForecaster(Forecaster):
    model_type = "lstm"

    def __init__(self, metric="all", target_cols=None, base_cols=None, seq_len: int = config.LSTM_SEQ_LEN,
                 epochs: int = config.LSTM_EPOCHS, hidden: int = 64):
        target_cols = target_cols or list(config.TARGET_COLS)
        super().__init__(metric, target_cols, base_cols or [])
        self.seq_len, self.epochs, self.hidden = seq_len, epochs, hidden
        self.feature_cols = list(LSTM_FEATURES)
        self.all_targets = list(target_cols)
        base_of = {t: b for m in config.METRICS.values() for t, b in zip(m["targets"], m["base"])}
        self.residual_base = [base_of.get(t) for t in self.all_targets]
        self.output_idx = list(range(len(target_cols)))
        self.net = None
        self.x_mean = self.x_std = self.y_mean = self.y_std = None
        self.history: list[dict] = []

    # ------------------------------------------------------------ helpers
    def _scaled_features(self, frame):
        X = frame[self.feature_cols].to_numpy(dtype=np.float32)
        X = (X - self.x_mean) / self.x_std
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def _base_matrix(self, frame) -> np.ndarray:
        cols = [frame[b].to_numpy(dtype=np.float32) if b else np.zeros(len(frame), np.float32)
                for b in self.residual_base]
        return np.nan_to_num(np.column_stack(cols))

    def _windows(self, X, positions):
        L = self.seq_len
        pad = np.repeat(X[:1], L - 1, axis=0)
        Xp = np.concatenate([pad, X], axis=0)  # position p in X -> p + L - 1 in Xp
        idx = np.asarray(positions)[:, None] + np.arange(L)[None, :]
        return Xp[idx]

    # ------------------------------------------------------------ API
    def fit(self, frame, train_idx):
        torch = _torch()
        torch.manual_seed(config.RANDOM_SEED)
        np.random.seed(config.RANDOM_SEED)
        train_idx = np.asarray(train_idx)
        train_idx = train_idx[train_idx >= self.seq_len - 1]
        Y = frame[self.all_targets].to_numpy(dtype=np.float32) - self._base_matrix(frame)
        ok = np.isfinite(Y[train_idx]).all(axis=1)
        train_idx = train_idx[ok]

        Xraw = frame[self.feature_cols].to_numpy(dtype=np.float32)[train_idx]
        self.x_mean = np.nanmean(Xraw, axis=0)
        self.x_std = np.nanstd(Xraw, axis=0)
        self.x_std[~np.isfinite(self.x_std) | (self.x_std < 1e-6)] = 1.0
        self.x_mean = np.nan_to_num(self.x_mean)
        self.y_mean = Y[train_idx].mean(axis=0)
        self.y_std = Y[train_idx].std(axis=0)
        self.y_std[self.y_std < 1e-6] = 1.0

        X = self._scaled_features(frame)
        Ys = ((Y - self.y_mean) / self.y_std).astype(np.float32)

        n_val = max(1, int(0.1 * len(train_idx)))  # chronological early-stopping split
        tr, va = train_idx[:-n_val], train_idx[-n_val:]
        Xtr, Ytr = torch.from_numpy(self._windows(X, tr)), torch.from_numpy(Ys[tr])
        Xva, Yva = torch.from_numpy(self._windows(X, va)), torch.from_numpy(Ys[va])

        self.net = _build_net(len(self.feature_cols), len(self.all_targets), self.hidden)
        opt = torch.optim.Adam(self.net.parameters(), lr=5e-4, weight_decay=1e-4)
        loss_fn = torch.nn.MSELoss()
        best, best_state, patience = np.inf, None, 0
        for epoch in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(Xtr))
            total = 0.0
            for i in range(0, len(perm), 256):
                b = perm[i:i + 256]
                opt.zero_grad()
                loss = loss_fn(self.net(Xtr[b]), Ytr[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                total += loss.item() * len(b)
            self.net.eval()
            with torch.no_grad():
                val = loss_fn(self.net(Xva), Yva).item()
            self.history.append({"epoch": epoch + 1, "train_loss": total / len(Xtr), "val_loss": val})
            if val < best - 1e-4:
                best, patience = val, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                patience += 1
                if patience >= 6:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        log.info("LSTM trained for %d epochs (best early-stopping loss %.4f)", len(self.history), best)
        return self

    def predict(self, frame, idx):
        torch = _torch()
        X = self._scaled_features(frame)
        W = torch.from_numpy(self._windows(X, np.asarray(idx)))
        self.net.eval()
        with torch.no_grad():
            out = self.net(W).numpy()
        out = out * self.y_std + self.y_mean + self._base_matrix(frame)[np.asarray(idx)]
        return out[:, self.output_idx]

    def for_metric(self, metric: str, target_cols: list[str], base_cols: list[str]) -> "LSTMForecaster":
        view = LSTMForecaster.__new__(LSTMForecaster)
        view.__dict__.update(self.__dict__)
        view.metric, view.target_cols, view.base_cols = metric, list(target_cols), list(base_cols)
        view.output_idx = [self.all_targets.index(c) for c in target_cols]
        return view

    # ------------------------------------------------------------ persistence
    def save(self, path: Path) -> None:
        torch = _torch()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), path / "lstm.pt")
        np.savez(path / "lstm_scalers.npz", x_mean=self.x_mean, x_std=self.x_std, y_mean=self.y_mean, y_std=self.y_std)
        (path / "lstm_config.json").write_text(json.dumps({
            "metric": self.metric, "target_cols": self.target_cols, "base_cols": self.base_cols,
            "all_targets": self.all_targets, "output_idx": self.output_idx, "residual_base": self.residual_base, "feature_cols": self.feature_cols,
            "seq_len": self.seq_len, "hidden": self.hidden, "history": self.history}), encoding="utf-8")

    @classmethod
    def load_dir(cls, path: Path, meta: dict | None = None) -> "LSTMForecaster":
        torch = _torch()
        path = Path(path)
        cfg = json.loads((path / "lstm_config.json").read_text(encoding="utf-8"))
        obj = cls(cfg["metric"], cfg["all_targets"], cfg["base_cols"], seq_len=cfg["seq_len"], hidden=cfg["hidden"])
        obj.target_cols = cfg["target_cols"]
        obj.output_idx = cfg["output_idx"]
        obj.residual_base = cfg.get("residual_base", obj.residual_base)
        obj.feature_cols = cfg["feature_cols"]
        obj.history = cfg.get("history", [])
        sc = np.load(path / "lstm_scalers.npz")
        obj.x_mean, obj.x_std, obj.y_mean, obj.y_std = sc["x_mean"], sc["x_std"], sc["y_mean"], sc["y_std"]
        obj.net = _build_net(len(obj.feature_cols), len(obj.all_targets), obj.hidden)
        obj.net.load_state_dict(torch.load(path / "lstm.pt", map_location="cpu"))
        obj.net.eval()
        return obj
