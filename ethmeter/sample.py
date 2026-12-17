"""Synthetic data for tests and the site preview. NOT market data: a random walk with regimes."""
from __future__ import annotations

import numpy as np
import pandas as pd


def candles(start="2020-01-01", end="2026-12-15 03:00", seed=7, p0=130.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="1h")
    n = len(idx)
    # a rough, made-up anchor path so the preview looks like a plausible market; noise on top
    anchors = pd.Series({"2020-01-01": 130, "2020-06-01": 240, "2021-05-10": 4000, "2021-07-20": 1800,
                         "2021-11-10": 4700, "2022-06-18": 1000, "2023-04-15": 2100, "2023-10-10": 1550,
                         "2024-03-12": 4000, "2024-08-05": 2200, "2024-12-15": 4000, "2025-04-09": 1450,
                         "2025-08-22": 4900, "2026-03-01": 2900, "2026-07-01": 3300, "2026-10-01": 2500,
                         "2026-12-15": 1450}, dtype=float)
    anchors.index = pd.to_datetime(anchors.index)
    base = np.interp(idx.asi8, anchors.index.asi8, np.log(anchors.to_numpy()))
    vol = 0.006 * np.exp(np.repeat(rng.normal(0, 0.3, n // 500 + 1), 500)[:n])
    noise = np.zeros(n)
    shocks = vol * rng.standard_t(4, n) / np.sqrt(2)
    for i in range(1, n):  # AR(1) deviation around the anchor path
        noise[i] = 0.997 * noise[i - 1] + shocks[i]
    close = np.exp(base + noise)
    r = np.diff(np.log(close), prepend=np.log(close[0]))
    p0 = close[0]
    open_ = np.r_[p0, close[:-1]]
    wick = np.abs(rng.normal(0, vol, n)) * close
    high = np.maximum(open_, close) + wick
    low = np.minimum(open_, close) - np.abs(rng.normal(0, vol, n)) * close
    volume = np.exp(rng.normal(9, 0.5, n)) * (1 + 40 * np.abs(r))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, idx)


def fear_greed(h: pd.DataFrame, seed=3) -> pd.Series:
    rng = np.random.default_rng(seed)
    d = h.close.resample("1D").last()
    mom = d.pct_change(14).fillna(0)
    v = np.clip(50 + 220 * mom + rng.normal(0, 8, len(d)), 3, 97).round()
    return pd.Series(v, d.index).loc["2024-07-01":]


def funding(h: pd.DataFrame, seed=5) -> pd.Series:
    rng = np.random.default_rng(seed)
    s = h.close.resample("8h").last()
    mom = s.pct_change(21).fillna(0)
    rate = 0.0001 + 0.0012 * mom + rng.normal(0, 0.00012, len(s))
    return pd.Series(rate, s.index + pd.Timedelta(hours=8)).loc["2020-01-01":]
