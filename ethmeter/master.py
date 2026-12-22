"""Master dataset: one row per hour with everything the meter knew at that hour.

Point-in-time by construction: every external series is aligned "as of" the reading time with the same delays the
meter uses (Fear & Greed from the time it was read; ETF day d from d+1 08:00 UTC; funding after settlement), so the file can
be backtested without lookahead. Rows already stored are never rewritten: the live part records exactly what the site
showed. History before the first live run was rebuilt with the same rules.
"""
from __future__ import annotations

import gzip
import io
import pathlib

import numpy as np
import pandas as pd

from . import core

DICTIONARY = [  # (column, meaning)
    ("time_utc", "Reading time = close of the hourly candle (UTC). The candle opened one hour earlier."),
    ("candle_close_utc", "Same as time_utc, stated explicitly: the close of the hourly candle (UTC). The candle opened one hour earlier."),
    ("open,high,low,close,volume", "Binance spot ETHUSDT 1h candle that just closed (volume in ETH)."),
    ("meter_v1, label_v1", "Bull/bear meter v1 (parts A–E, backtested) and its band."),
    ("meter_v2, label_v2", "Meter v2 (adds F sentiment and G ETF flows). Part E counts only in a deep drawdown (25%+ below the 90-day high) with 2+ of the 6 reversal signs, scored (signs − 1) / 5; rows with rule_version before 2026-12-22 used signs / 6 whenever 25%+ below."),
    ("v1_A..v1_E, v2_A..v2_G", "Part scores, −1 (bearish) to +1 (bullish)."),
    ("w2_A..w2_G", "Weight each part actually carried in v2 at that hour (0 = no data). w2_E is 15 only when 25%+ below the 90-day high with 2+ reversal signs, else 0 (before rule_version 2026-12-22: 15 whenever 25%+ below)."),
    ("A1..G2", "Every input score, −1 to +1 (see the Methodology page for definitions)."),
    ("fg_value, fg_time", "ethereumfear.com Fear & Greed used at that hour, and when it was read (UTC). Read every 6 hours and used from that moment."),
    ("fund_used_source, fund_used_24h, fund_used_pct", "Funding behind F2: exchange, 24h average of 8h-equivalent rates, percentile vs the past 365 days."),
    ("fund_<exchange>_8h", "Latest settled ETH perp funding per exchange, as an 8h-equivalent rate (Hyperliquid hourly × 8)."),
    ("etf_date", "Latest US trading day of spot ETH ETF flows counted at that hour (used from 08:00 UTC the next day)."),
    ("etf_flow_usd_m, etf_flow_eth", "That day's total net flow, US$m and ETH (US$ ÷ that day's ETH close)."),
    ("etf_5d_usd_m, etf_5d_eth, etf_30d_usd_m", "Rolling 5-trading-day and 30-calendar-day net flow."),
    ("etf_streak_days, etf_streak_usd_m, etf_streak_eth", "Current same-direction streak (negative = outflows)."),
    ("recorded", "'live' if written by the hourly job at that hour; 'late' if written by a later run after a missed hour (using only data that existed by then); 'rebuilt' if reconstructed from history. Live and late rows are never rewritten."),
    ("rule_version", "Scoring rules the row was computed under: " + "; ".join(f"{k}: {v['change']}" for k, v in core.RULE_VERSIONS.items())
     + " Rebuilt rows always follow the current rules; live and late rows keep the rules in force when they were written."),
]


def _asof(s: pd.Series | None, read_times: pd.DatetimeIndex, delay: pd.Timedelta) -> np.ndarray:
    if s is None or len(s) == 0:
        return np.full(len(read_times), np.nan)
    s = s.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s.index = s.index + delay
    return s.reindex(read_times, method="ffill").to_numpy()


def build(h: pd.DataFrame, out: dict, fg: pd.Series | None, funding: dict[str, pd.Series],
          used_exchange: str | None, etf_flows: pd.Series | None) -> pd.DataFrame:
    """All hours after warm-up. `funding` maps exchange -> stored rates (8h-equivalent)."""
    sc, f = out["scores"], out["features"]
    idx = sc.index
    read = idx + pd.Timedelta(hours=1)
    df = pd.DataFrame(index=read)
    df.index.name = "time_utc"
    hh = h.reindex(idx)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = hh[c].to_numpy()
    df["meter_v1"], df["meter_v2"] = out["m1"].to_numpy(), out["m2"].to_numpy()
    df["label_v1"] = [core.label(x) for x in df.meter_v1]
    df["label_v2"] = [core.label(x) for x in df.meter_v2]
    for p in core.WEIGHTS["v1"]:
        df[f"v1_{p}"] = out["p1"][p].to_numpy()
    for p in core.WEIGHTS["v2"]:
        df[f"v2_{p}"] = out["p2"][p].to_numpy()
    W2 = core.effective_weights(sc, "v2")
    for p in core.WEIGHTS["v2"]:
        df[f"w2_{p}"] = W2[p].to_numpy()
    for k in core.INPUTS:
        df[k] = sc[k].to_numpy() if k in sc else np.nan

    # Fear & Greed (used from the next day)
    df["fg_value"] = sc["fg"].to_numpy()
    ft = pd.to_datetime(sc["fg_time"])
    df["fg_time"] = np.where(ft.notna(), ft.dt.strftime("%Y-%m-%d %H:%M"), None)

    # funding: what F2 used, plus every exchange's latest settled rate
    df["fund_used_24h"], df["fund_used_pct"] = sc["f24"].to_numpy(), sc["f24_pct"].to_numpy()
    df["fund_used_source"] = np.where(pd.notna(df["fund_used_24h"]), used_exchange or "", None)
    for ex, s in funding.items():
        df[f"fund_{ex}_8h"] = _asof(s, read, pd.Timedelta(0))

    # ETF flows (day d used from d+1 08:00 UTC)
    if etf_flows is not None and len(etf_flows):
        d = core.etf_daily_scores(etf_flows, h.close)
        fl = etf_flows.dropna().sort_index()
        d["sum30"] = [fl[(fl.index > t - pd.Timedelta(days=30)) & (fl.index <= t)].sum() for t in fl.index]
        dl = core.ETF_DELAY
        df["etf_date"] = _asof(pd.Series(d.index, d.index), read, dl)
        for col, src in [("etf_flow_usd_m", "flow"), ("etf_flow_eth", "flow_eth"), ("etf_5d_usd_m", "sum5"),
                         ("etf_5d_eth", "sum5_eth"), ("etf_30d_usd_m", "sum30"), ("etf_streak_days", "streak"),
                         ("etf_streak_usd_m", "cum"), ("etf_streak_eth", "cum_eth")]:
            df[col] = _asof(d[src], read, dl)
    for c in ("etf_date",):
        if c in df:
            df[c] = pd.to_datetime(df[c]).dt.strftime("%Y-%m-%d").where(pd.notna(df[c]), None)
    df["candle_close_utc"] = df.index.strftime("%Y-%m-%d %H:%M")
    df["rule_version"] = core.RULE_VERSION
    return df


TEXT_COLS = {"label_v1", "label_v2", "fg_time", "fund_used_source", "etf_date", "recorded", "rule_version", "candle_close_utc"}


def to_csv_gz(df: pd.DataFrame, path: pathlib.Path) -> int:
    out = df.copy()
    for c in out.columns:
        if c not in TEXT_COLS:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(6)
    buf = io.StringIO()
    out.to_csv(buf, date_format="%Y-%m-%d %H:%M")
    data = gzip.compress(buf.getvalue().encode(), mtime=0)
    path.write_bytes(data)
    return len(data)


def dictionary_md() -> str:
    lines = ["# ETH Bull/Bear Meter — master dataset", "",
             "One row per hour. Every value is what the meter knew at that hour (no lookahead).", "",
             "| Column(s) | Meaning |", "|---|---|"]
    lines += [f"| `{c}` | {m} |" for c, m in DICTIONARY]
    return "\n".join(lines) + "\n"
