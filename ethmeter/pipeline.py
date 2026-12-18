"""Glue: fetch -> store -> compute -> JSON for the website. Side effects live here and in __main__."""
from __future__ import annotations

import json
import math
import os
import pathlib

import numpy as np
import pandas as pd

from . import alerts, core, etf, explain, master, situation, sources, store, structure, validate

FIRST_CANDLE = pd.Timestamp("2019-06-01")  # Binance spot; 200-day warm-up -> first reading Dec 2019
FIRST_FUNDING = pd.Timestamp("2019-10-01")
FUNDING_ORDER = ["binance", "okx", "bybit", "hyperliquid"]
CRITICAL = {"binance_klines"}


# ------------------------------------------------------------------ fetching
def attempt(con, name: str, fn):
    """Run fn(); record success/failure in source_status; return result or None."""
    try:
        out = fn()
        store.record(con, name, True)
        return out
    except Exception as e:  # noqa: BLE001  network sources fail in many ways; we keep going
        store.record(con, name, False, f"{type(e).__name__}: {e}")
        print(f"[warn] {name}: {type(e).__name__}: {e}")
        return None


def fetch_candles(con) -> int:
    last = store.last_candle(con)
    start = FIRST_CANDLE if last is None else last + pd.Timedelta(hours=1)
    df = attempt(con, "binance_klines", lambda: sources.klines(start))
    return 0 if df is None else store.upsert_candles(con, df)


def fetch_binance_archive(con) -> int:
    """Binance ETH funding history from the public archive (monthly files), for regions where the API is blocked.
    Checked when the last stored Binance settlement is older than the start of last month."""
    have = store.funding(con, "binance")
    month_start = pd.Timestamp.now("UTC").tz_localize(None).normalize().replace(day=1)
    if len(have) and have.index[-1] >= month_start - pd.offsets.MonthBegin(1) - pd.Timedelta(hours=8):
        return 0
    start = have.index[-1] + pd.Timedelta(seconds=1) if len(have) else FIRST_FUNDING
    s = attempt(con, "funding_binance_archive", lambda: sources.funding_binance_archive(start))
    return 0 if s is None else store.upsert_funding(con, "binance", s)


def fetch_funding(con) -> None:
    """Primary Binance; fallbacks only if it fails. Hyperliquid is always tried (F3 display)."""
    got_primary = False
    for ex in FUNDING_ORDER:
        if got_primary and ex != "hyperliquid":
            continue
        have = store.funding(con, ex)
        start = have.index[-1] + pd.Timedelta(seconds=1) if len(have) else (
            FIRST_FUNDING if ex == "binance" else pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(days=400))
        s = attempt(con, f"funding_{ex}", lambda: store.upsert_funding(con, ex, sources.FUNDING[ex](start)) >= 0)
        if s:
            got_primary = got_primary or ex != "hyperliquid"


FG_EVERY = pd.Timedelta(hours=6)


def fetch_fear_greed(con) -> None:
    """ethereumfear.com only (Ethereum-specific). Read every 6 hours; each reading is stored with the time it was
    read and used by the meter from that moment."""
    st = store.status(con).get("fg_ethereumfear")
    now = pd.Timestamp.now("UTC").tz_localize(None)
    last = store.fg_obs(con, "ethereumfear")
    if len(last) and now - last.index[-1] < FG_EVERY and st and not st["failures"]:
        return
    v = attempt(con, "fg_ethereumfear", sources.fg_ethereumfear)
    if v is not None:
        store.add_fg_obs(con, "ethereumfear", now.floor("min"), v)
        store.upsert_fg(con, "ethereumfear", pd.Series({now.normalize(): v}))  # last reading of each day


def fetch_etf(con) -> None:
    """Farside's full table. Checked every run until the previous US trading day's row is complete
    (it usually is by 08:00 UTC = 13:30 IST), then only every 6 hours. SoSoValue as fallback when SOSO_API_KEY is set."""
    now = pd.Timestamp.now("UTC").tz_localize(None)
    have = store.etf(con, "farside")
    prev_bday = (now.normalize() - pd.offsets.BDay(1))
    st = store.status(con).get("etf_farside")
    if len(have) and have.index[-1] >= prev_bday and st and st["last_ok"]:
        if now - pd.Timestamp(st["last_ok"]).tz_localize(None) < pd.Timedelta(hours=6):
            return
    s = attempt(con, "etf_farside", sources.etf_flows_farside)
    if s is not None:
        store.upsert_etf(con, "farside", s)
        return
    key = os.environ.get("SOSO_API_KEY")
    if key:
        s = attempt(con, "etf_sosovalue", lambda: sources.etf_flows_sosovalue(key))
        if s is not None:
            store.upsert_etf(con, "sosovalue", s)


def choose_etf(con) -> tuple[pd.Series, str]:
    fa, so = store.etf(con, "farside"), store.etf(con, "sosovalue")
    if len(so) and (fa.empty or so.index[-1] > fa.index[-1]):
        return fa.combine_first(so) if len(fa) else so, "Farside + SoSoValue"
    return fa, "Farside Investors"


# ------------------------------------------------------------------ choosing inputs
def choose_fg(con) -> tuple[pd.Series, str]:
    """Ethereum-specific index only (no general crypto index), as readings by the time they were read."""
    return store.fg_obs(con, "ethereumfear"), "ethereumfear.com"


def choose_funding(con) -> tuple[pd.Series, str]:
    """Binance is the benchmark. Where its live feed is blocked, use its archive history and continue with the first
    fallback exchange (OKX, Bybit, Hyperliquid) after the archive ends, so F2's 1-year ranking has real history."""
    now = pd.Timestamp.now("UTC").tz_localize(None)
    bn = store.funding(con, "binance")
    if len(bn) and now - bn.index[-1] < pd.Timedelta(days=1):
        return bn, "binance"
    for ex in FUNDING_ORDER[1:]:
        s = store.funding(con, ex)
        if len(s) and now - s.index[-1] < pd.Timedelta(days=1):
            if len(bn):
                tail = s[s.index > bn.index[-1]]
                return pd.concat([bn, tail]).sort_index(), f"binance archive to {bn.index[-1]:%d %b %Y}, then {ex}"
            return s, ex
    return bn, "binance"


# ------------------------------------------------------------------ compute + persist
def run_compute(con, h: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict, dict]:
    h = core.regularize(store.candles(con) if h is None else h)
    fg, fg_src = choose_fg(con)
    fu, fu_src = choose_funding(con)
    et, et_src = choose_etf(con)
    out = core.compute(h, fg, fu, et)
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    fg_starting = False  # readings are used as soon as they are read
    meta = {"fg_source": fg_src, "funding_source": fu_src, "etf_source": et_src, "etf_flows": et, "price": h.close,
            "fg_series": fg, "funding_all": {ex: store.funding(con, ex) for ex in FUNDING_ORDER},
            "fg_starting": False, "fg_today": None,
            "hl_funding": store.funding(con, "hyperliquid"), "binance_funding": store.funding(con, "binance")}
    return h, out, meta


def meter_rows(out: dict) -> pd.DataFrame:
    df = pd.concat([out["features"][["close"]], out["m1"], out["m2"],
                    out["p1"].add_prefix("v1_"), out["p2"].add_prefix("v2_"), out["scores"][list(core.INPUTS)]], axis=1)
    df.index = df.index + pd.Timedelta(hours=1)  # stored by reading time (= candle close)
    return df


# ------------------------------------------------------------------ JSON for the site
def _r(x, n=3):
    if x is None: return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, n) if math.isfinite(x) else None


def _iso(t: pd.Timestamp) -> str:
    return pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ")


def latest_json(h, out, meta, status: dict, sample: bool = False) -> dict:
    f, sc = out["features"], out["scores"]
    i = -1
    t_read = f.index[i] + pd.Timedelta(hours=1)
    frow, srow = f.iloc[i].to_dict(), sc.iloc[i].to_dict()
    extra = {"fg_today": meta.get("fg_today")}
    texts = explain.describe({**frow, **srow, **extra}, srow)
    cur = explain.current({**frow, **srow, **extra})

    def version(v):
        m = out["m1" if v == "v1" else "m2"]
        pt = out["p1" if v == "v1" else "p2"].iloc[i]
        w = core.WEIGHTS[v]
        we = core.effective_weights(out["scores"].iloc[[i]], v).iloc[0]  # this hour's weights (missing data, inactive E)
        wsum = float(we.sum())
        ago = lambda n: _r(m.iloc[-1 - n], 1) if len(m) > n else None
        W_all = core.effective_weights(out["scores"], v)
        P_all = out["p1" if v == "v1" else "p2"]

        def pts(j):
            we_j, pt_j = W_all.iloc[j], P_all.iloc[j]
            tot = float(we_j.sum())
            return {p: (50 * we_j[p] * pt_j[p] / tot if we_j[p] > 0 and pd.notna(pt_j[p]) else None) for p in w}

        def row(j):
            return {"f": {**f.iloc[j].to_dict(), **sc.iloc[j].to_dict()}, "s": sc.iloc[j].to_dict()}

        changes = {}
        for lab, n in (("24h", 24), ("7d", 168), ("30d", 720)):
            if len(m) > n:
                j0 = len(m) - 1 - n
                ch = explain.what_changed(row(j0), row(len(m) - 1), pts(j0), pts(len(m) - 1), core.PARTS)
                c0, c1 = float(f.close.iloc[j0]), float(f.close.iloc[-1])
                ch["price"] = {"from": round(c0, 2), "to": round(c1, 2), "pct": round((c1 / c0 - 1) * 100, 1)}
                changes[lab] = ch
        return {"meter": _r(m.iloc[i], 1), "label": core.label(m.iloc[i]),
                "ago": {"24h": ago(24), "7d": ago(168), "30d": ago(720)}, "changes": changes,
                "parts": [{"id": p, "name": core.PARTS[p], "weight": w[p], "active": bool(we[p] > 0), "score": _r(pt[p]),
                           "points": _r(50 * we[p] * pt[p] / wsum, 1) if pd.notna(pt[p]) and we[p] > 0 else None} for p in w]}

    cond, tk_dir = alerts.conditions(out)
    active = [{"id": k, **alerts.DEFS[k], **({"detail": tk_dir.iloc[i]} if k == "tk_cross" else {})}
              for k in cond if cond[k].iloc[i]]
    if not cond["long_filter"].iloc[i]:
        active.append({"id": "long_filter_off", **alerts.DEFS["long_filter"], "title": "Long filter OFF"})
    now = pd.Timestamp.now("UTC").tz_localize(None)
    fresh = {
        "candles": {"last": _iso(t_read), "stale": bool(now - t_read > pd.Timedelta(hours=2))},
        "fear_greed": {"source": meta["fg_source"], "value": _r(sc["fg"].iloc[i], 0),
                       "stale": bool(pd.isna(srow.get("F1"))) and not meta.get("fg_starting", False),
                       "starting": bool(meta.get("fg_starting", False)), "today": meta.get("fg_today")},
        "funding": {"source": meta["funding_source"], "stale": bool(pd.isna(srow.get("F2")))},
        "etf": {"source": meta.get("etf_source", "none"), "stale": bool(pd.isna(srow.get("G1"))),
                "last_day": str(pd.Timestamp(srow["etf_date"]).date()) if pd.notna(srow.get("etf_date")) else None},
    }
    hl, bn = meta["hl_funding"], meta["binance_funding"]
    f3 = None
    if len(hl) and len(bn):
        last24 = lambda x: x[x.index > x.index[-1] - pd.Timedelta(hours=24)].mean() * 100
        f3 = {"hyperliquid_24h": _r(last24(hl), 4), "binance_24h": _r(last24(bn), 4)}
    return {
        "sample": sample, "generated_at": _iso(now), "as_of": _iso(t_read), "close": _r(frow["close"], 2),
        "v1": version("v1"), "v2": version("v2"),
        "inputs": [{"id": k, "part": p, "name": n, "score": _r(srow.get(k)), "current": cur.get(k, "n/a"),
                    "value": texts.get(k, ("n/a", ""))[0], "reason": texts.get(k, ("", "Not enough data"))[1]}
                   for k, (p, n) in core.INPUTS.items()],
        "e_signs": [{"id": k, "name": n, "on": bool(frow.get(k))} for k, n in core.E_SIGNS.items()],
        "alerts": active, "freshness": fresh, "sources": status, "f3": f3,
        "bands": core.BANDS,
    }


def history_json(out: dict, stored: pd.DataFrame | None) -> dict:
    """Hourly for the last 400 days, daily (00:00 UTC readings) for all time. Rows: [t, close, v1, v2]."""
    df = stored if stored is not None and len(stored) else meter_rows(out)
    df = df[["close", "meter_v1", "meter_v2"]]
    rows = lambda d: [[int(t.timestamp()), _r(c, 2), _r(a, 1), _r(b, 1)] for t, (c, a, b) in zip(d.index, d.to_numpy())]
    recent = df[df.index >= df.index[-1] - pd.Timedelta(days=400)]
    daily = df[df.index.hour == 0]
    return {"hourly": rows(recent), "daily": rows(daily)}


def alerts_json(out: dict) -> dict:
    cond, _ = alerts.conditions(out)
    ev = alerts.events(cond)
    shift = pd.Timedelta(hours=1)
    defs = {**alerts.DEFS, "long_filter_off": {**alerts.DEFS["long_filter"], "title": "Long filter OFF"}}
    return {"definitions": defs,
            "events": [{"alert": e["alert"], "title": defs[e["alert"]]["title"], "tone": defs[e["alert"]]["tone"],
                        "start": int((e["start"] + shift).timestamp()),
                        "end": int((e["end"] + shift).timestamp()) if e["end"] is not None else None}
                       for e in ev if e["alert"] != "low_no_confirm"]}


def master_rows(h, out, meta) -> pd.DataFrame:
    fund = {ex: s for ex, s in (meta.get("funding_all") or {}).items() if len(s)}
    return master.build(h, out, meta.get("fg_series"), fund, meta.get("funding_source"), meta.get("etf_flows"))


def write_site(outdir: str | pathlib.Path, h, out, meta, status, stored=None, sample=False, with_validation=True,
               note: str | None = None, master_df: pd.DataFrame | None = None):
    d = pathlib.Path(outdir)
    d.mkdir(parents=True, exist_ok=True)
    dump = lambda name, obj: (d / name).write_text(json.dumps(obj, separators=(",", ":"), default=str))
    lj = latest_json(h, out, meta, status, sample)
    st = structure.build(h, core.features(h.iloc[-1000 * 24:]), out["p1"].iloc[-1].to_dict())
    lj["structure"] = {k: {"tag": v["thesis"]["verdict"], "tone": {"Bullish": "bull", "Bearish": "bear"}.get(v["thesis"]["verdict"], "info"),
                           "swings": v["tag"], "part": v["part"]} for k, v in st.items()}
    lj["note"] = note
    lj["situation"] = situation.build(h, out, st)
    g = next((p for p in lj["v2"]["parts"] if p["id"] == "G"), None)
    W2 = core.effective_weights(out["scores"].iloc[[-1]], "v2").iloc[0]
    lj["etf"] = etf.summary(meta.get("etf_flows"), meta.get("price", h.close), out["scores"].iloc[-1].to_dict(),
                            g["points"] if g else None, float(W2["G"] / W2.sum()) if W2.sum() else None)
    dump("latest.json", lj)
    dump("structure.json", st)
    dump("history.json", history_json(out, stored))
    dump("alerts.json", alerts_json(out))
    if with_validation or not (d / "validation.json").exists():
        dump("validation.json", validate.run(h, out))
    if master_df is not None and len(master_df):
        n = master.to_csv_gz(master_df, d / "eth_meter_master.csv.gz")
        (d / "eth_meter_master_columns.md").write_text(master.dictionary_md())
        print(f"master dataset: {len(master_df):,} rows x {master_df.shape[1]} columns, {n / 1e6:.1f} MB gzipped")
