"""'Right now' blurb: last close, trend, nearest supports/resistances from confirmed swing points on
4h, daily and weekly candles, and what happens if the nearest level holds or breaks. Deterministic."""
from __future__ import annotations

import pandas as pd

from . import core
from .structure import bars, swings

SOURCES = [  # (timeframe, rule, pivot bars, history used, rank, label)
    ("4h", "4h", 3, pd.Timedelta(days=45), 1, "4h swing"),
    ("daily", "1D", 4, pd.Timedelta(days=730), 2, "daily swing"),
    ("weekly", "W-MON", 3, None, 3, "weekly swing"),
]
MERGE = 0.025   # levels within 2.5% are one zone; the higher timeframe names it
MIN_GAP = 0.0075  # ignore levels closer than 0.75%: price is sitting on them


def _usd(x): return f"${x:,.0f}"


def candidates(h: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tf, rule, n, span, rank, lab in SOURCES:
        hh = h if span is None else h[h.index > h.index[-1] - span]
        sw = swings(bars(hh, rule), n)
        for r in sw.itertuples():
            rows.append({"price": r.price, "kind": "low" if r.type == "L" else "high", "tf": tf, "rank": rank,
                         "t": r.t, "label": lab})
    return pd.DataFrame(rows)


def zones(c: pd.DataFrame, close: float, side: str) -> list[dict]:
    """Supports below (any swing point below price acts as support), resistances above; merged into zones."""
    sel = c[c.price < close * (1 - MIN_GAP)] if side == "support" else c[c.price > close * (1 + MIN_GAP)]
    sel = sel.sort_values("price", ascending=(side != "support"))
    out = []
    for r in sel.itertuples():
        if out and abs(r.price / out[-1]["price"] - 1) < MERGE:
            z = out[-1]
            z["touches"] += 1
            if (r.rank, r.t) > (z["rank"], z["t"]):
                z.update(price=float(r.price), tf=r.tf, rank=r.rank, t=r.t, label=r.label, kind=r.kind)
            continue
        out.append({"price": float(r.price), "tf": r.tf, "rank": r.rank, "t": r.t, "label": r.label,
                    "kind": r.kind, "touches": 1})
    for z in out:
        z["dist"] = z["price"] / close - 1
        flipped = (side == "resistance" and z["kind"] == "low") or (side == "support" and z["kind"] == "high")
        base = f"{z['tf']} {'low' if z['kind'] == 'low' else 'high'}, {pd.Timestamp(z['t']).strftime('%-d %b %Y')}"
        z["what"] = (("old support: " if side == "resistance" else "old resistance: ") + base) if flipped else base
    return out


def build(h: pd.DataFrame, out: dict, flips: dict | None = None) -> dict:
    """flips: structure.json-style dict per timeframe with thesis.flips (optional), to name the meter's turn level."""
    close = float(h.close.iloc[-1])
    t_read = h.index[-1] + pd.Timedelta(hours=1)
    m = float(out["m1"].iloc[-1])
    m24 = float(out["m1"].iloc[-25]) if len(out["m1"]) > 25 else m
    c24 = float(h.close.iloc[-25])
    band = core.label(m)
    c = candidates(h)
    sup, res = zones(c, close, "support")[:4], zones(c, close, "resistance")[:4]
    trend = "down" if m < 40 else "up" if m > 60 else "flat"
    first_flip = None
    for k in ("short", "medium"):
        fl = [x for x in ((flips or {}).get(k, {}).get("thesis", {}).get("flips", [])) if not x["met"]]
        if fl:
            first_flip = fl[0]; break

    lead = (f"Last hourly close {_usd(close)} at {t_read:%H:%M} UTC on {t_read:%-d %b} "
            f"({(close / c24 - 1) * 100:+.1f}% in 24h). The meter is {m:.0f} ({band.lower()}), "
            + (f"{'down' if m < m24 else 'up'} from {m24:.0f} a day ago." if abs(m - m24) >= 0.5 else "about the same as a day ago."))
    pct = lambda z: f"{z['dist'] * 100:+.1f}%"
    lv = lambda z: f"{_usd(z['price'])} ({z['what']}, {pct(z)})"
    if trend == "down":
        over = sorted(([{"price": first_flip["level"], "dist": first_flip["dist"],
                         "what": "where the meter's " + _short(first_flip) + " input turns up"}] if first_flip else [])
                      + res[:2], key=lambda z: z["price"])[:2]
        body = ("ETH is in a downtrend, so the levels that matter are supports below. "
                + (f"The nearest is {lv(sup[0])}. " if sup else "There is no swing support below in the data: price is at new lows. ")
                + (f"If it holds, the first level to win back is {lv(over[0])}" + (f", then {lv(over[1])}." if len(over) > 1 else ".") if over else "")
                + (f" If it breaks, the next support is {lv(sup[1])}" + (f", then {_usd(sup[2]['price'])} ({pct(sup[2])})." if len(sup) > 2 else ".")
                   if len(sup) > 1 else ""))
    elif trend == "up":
        body = (f"ETH is in an uptrend, so the levels that matter are resistances above. "
                + (f"The next is {lv(res[0])}" + (f", then {lv(res[1])}." if len(res) > 1 else ".") if res
                   else "There is no swing resistance above in the data — price is at new highs.")
                + (f" On pullbacks, support to hold is {lv(sup[0])}; below that, {lv(sup[1])}." if len(sup) > 1 else
                   f" On pullbacks, support to hold is {lv(sup[0])}." if sup else ""))
    else:
        body = ("ETH is between trends (meter neutral), so both sides matter. "
                + (f"Resistance overhead: {lv(res[0])}. " if res else "")
                + (f"Support below: {lv(sup[0])}. " if sup else "")
                + "A close beyond either is the next signal.")
    srow = out["scores"].iloc[-1]
    if pd.notna(srow.get("etf_streak")) and pd.notna(srow.get("etf_cum_eth")):
        n, ce, s5, s5u = int(srow["etf_streak"]), float(srow["etf_cum_eth"]), float(srow["etf_sum5_eth"]), float(srow["etf_sum5"])
        kk = lambda x: ("+" if x > 0 else "−") + f"{abs(x) / 1000:,.0f}k ETH"
        mm = lambda x: ("+" if x > 0 else "−") + f"${abs(x):,.0f}m"
        body += ((f" ETF flows: {abs(n)} straight days of {'outflows' if n < 0 else 'inflows'} ({kk(ce)})" if abs(n) >= 2 else " ETF flows: no streak")
                 + f", {kk(s5)} ({mm(s5u)}) over 5 days"
                 + (" — institutions are selling into this move." if n <= -3 and ce <= -60_000 else
                    " — institutions are buying." if n >= 3 and ce >= 60_000 else "."))
    ladder = ([{"side": "resistance", **_clean(z)} for z in reversed(res)] + [{"side": "price", "price": close, "dist": 0.0, "what": "last hourly close"}]
              + [{"side": "support", **_clean(z)} for z in sup])
    return {"close": close, "as_of": t_read.strftime("%Y-%m-%dT%H:%M:%SZ"), "trend": trend,
            "lead": lead, "body": body, "ladder": ladder,
            "note": "Levels are past swing highs and lows (4h, daily, weekly), merged when within 2.5% of each other. Rule-based, not a forecast."}


def _short(f: dict) -> str:
    w = f["what"]
    return ("4h Kijun" if "Kijun" in w else "4h cloud" if "4h cloud" in w else "7-day return" if "7 days" in w
            else "21-day EMA" if "21-day" in w else "30-day VWAP" if "VWAP" in w else "28-day return" if "28 days" in w
            else f["input"])


def _clean(z):
    return {"price": round(z["price"], 2), "dist": round(z["dist"], 4), "what": z["what"], "tf": z["tf"], "touches": z["touches"]}
