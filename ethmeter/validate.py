"""Section 7 validation, ported from meter.py: forward returns by band, long-only >= 60 rule, correlations."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core import D

SPANS = (("all", slice(None)), ("2021-23", slice(None, "2023-12-31")), ("2024-26", slice("2024-01-01", None)))
ZONES = ["0-20", "20-40", "40-60", "60-80", "80-100"]


def bands(close: pd.Series, m: pd.Series) -> list[dict]:
    c = close.reindex(m.index)
    df = pd.DataFrame({"m": m, "f7": c.shift(-7 * D) / c - 1, "f30": c.shift(-30 * D) / c - 1}).dropna(subset=["m"])
    df["zone"] = pd.cut(df.m, [0, 20, 40, 60, 80, 100], labels=ZONES, include_lowest=True)
    rows = []
    for span, sl in SPANS:
        part = df.loc[sl]
        if part.empty:
            continue
        g = part.groupby("zone", observed=False)
        n = g.size()
        for z in ZONES:
            x = part[part.zone == z]
            rows.append({"span": span, "band": z, "pct_time": float(n[z] / n.sum() * 100) if n.sum() else None,
                         "f7_avg": _f(x.f7.mean() * 100), "f7_up": _f((x.f7.dropna() > 0).mean() * 100),
                         "f30_avg": _f(x.f30.mean() * 100)})
    return rows


def _f(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 2)


def long_only(h: pd.DataFrame, m: pd.Series, hi_th=60, cost=0.0007) -> dict:
    """Checked daily at 00:00 UTC (row hour 0, as meter.trade_meter), long if >= hi_th, trade next open."""
    c = h.close.reindex(m.index)
    daily = m[m.index.hour == 0].dropna()
    if len(daily) < 60:
        return {}
    target = pd.Series(np.where(daily >= hi_th, 1, 0), daily.index)
    pos = target.shift(1, freq="h").reindex(m.index, method="ffill").fillna(0)
    r = pos * (c / c.shift() - 1) - pos.diff().abs().fillna(0) * cost - (pos > 0) * 0.0001 / 8
    eq = (1 + r.fillna(0)).cumprod()
    bh = c / c.dropna().iloc[0]

    def cagr(e):
        e = e.dropna()
        if len(e) < 2: return None
        e = e / e.iloc[0]
        yrs = (e.index[-1] - e.index[0]).days / 365.25
        return _f((e.iloc[-1] ** (1 / yrs) - 1) * 100) if yrs > 0.2 else None

    dd = lambda e: _f((e / e.cummax() - 1).min() * 100)
    return {"rule": f"long-only when meter ≥ {hi_th} (00:00 UTC, 0.07%/side)",
            "cagr": cagr(eq), "cagr_2021_23": cagr(eq.loc[:"2023-12-31"]), "cagr_2024_26": cagr(eq.loc["2024-01-01":]),
            "max_dd": dd(eq), "time_in_market": _f((pos > 0).mean() * 100),
            "eth_cagr": cagr(bh), "eth_max_dd": dd(bh)}


def correlations(close: pd.Series, scores: pd.DataFrame, meters: dict) -> dict:
    f30 = (close.shift(-30 * D) / close - 1).reindex(scores.index)
    out = {k: _f(scores[k].astype(float).corr(f30)) for k in scores if k[0] in "ABCDEF" and len(k) <= 2}
    out.update({k: _f(v.corr(f30)) for k, v in meters.items()})
    return out


def run(h: pd.DataFrame, out: dict) -> dict:
    res = {"start": str(out["m1"].index[0]), "end": str(out["m1"].index[-1])}
    for v in ("v1", "v2"):
        m = out["m1" if v == "v1" else "m2"]
        m = m if v == "v1" else m.where(out["scores"][["F1", "F2"]].notna().any(axis=1))
        res[v] = {"bands": bands(h.close, m), "long_only": long_only(h, m),
                  "coverage_from": str(m.dropna().index[0]) if m.notna().any() else None}
    res["correlations"] = correlations(h.close, out["scores"], {"meter_v1": out["m1"], "meter_v2": out["m2"]})
    return res
