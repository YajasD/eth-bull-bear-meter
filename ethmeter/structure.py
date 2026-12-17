"""Market structure per timeframe: swing highs/lows, HH/HL/LH/LL labels, a structure tag and chart data.
Display only: it does not change the meter score (parts A-E stay exactly as backtested).

Timeframes mirror the meter's parts:  short = 4h candles (part C), medium = daily (part B), long = weekly (part A).
A swing high at bar k needs the n bars on each side to be lower, so it is CONFIRMED only n bars later; no lookahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TF = {
    "short": dict(part="C", rule="4h", bars=180, n=3, label="Short term · 4h candles · last 30 days",
                  lines={"4h EMA 12": "e12_4h", "4h EMA 21": "e21_4h"}),
    "medium": dict(part="B", rule="1D", bars=150, n=4, label="Medium term · daily candles · last 5 months",
                   lines={"EMA 20d": "ema20", "EMA 50d": "ema50", "VWAP 30d": "vwap"}),
    "long": dict(part="A", rule="W-MON", bars=110, n=3, label="Long term · weekly candles · last 2 years",
                 lines={"SMA 200d": "sma200", "SMA 20w": "sma140"}),
}


def bars(h: pd.DataFrame, rule: str) -> pd.DataFrame:
    """OHLC on UTC boundaries; the last bar may still be forming (flagged)."""
    kw = dict(label="left", closed="left") if rule.startswith("W") else {}
    b = h.resample(rule, **kw).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    step = pd.Timedelta(weeks=1) if rule.startswith("W") else pd.Timedelta(rule)
    last_close = h.index[-1] + pd.Timedelta(hours=1)
    b["forming"] = (b.index + step) > last_close
    return b


def swings(b: pd.DataFrame, n: int) -> pd.DataFrame:
    """Confirmed pivots on closed bars, alternating high/low (consecutive same-type pivots keep the extreme)."""
    c = b[~b.forming]
    hi, lo = c.high.to_numpy(), c.low.to_numpy()
    raw = []
    for k in range(n, len(c) - n):
        if hi[k] == hi[k - n:k + n + 1].max() and hi[k] > hi[k - n:k].max():
            raw.append((c.index[k], hi[k], "H"))
        if lo[k] == lo[k - n:k + n + 1].min() and lo[k] < lo[k - n:k].min():
            raw.append((c.index[k], lo[k], "L"))
    alt = []
    for t, p, typ in raw:
        if alt and alt[-1][2] == typ:
            if (typ == "H" and p > alt[-1][1]) or (typ == "L" and p < alt[-1][1]):
                alt[-1] = (t, p, typ)
            continue
        alt.append((t, p, typ))
    out = []
    prev = {"H": None, "L": None}
    for t, p, typ in alt:
        q = prev[typ]
        lab = ("HH" if p > q else "LH") if typ == "H" and q is not None else \
              ("HL" if p > q else "LL") if typ == "L" and q is not None else typ
        out.append({"t": t, "price": float(p), "type": typ, "label": lab})
        prev[typ] = p
    return pd.DataFrame(out, columns=["t", "price", "type", "label"])


def classify(sw: pd.DataFrame, close: float) -> dict:
    """Tag from the last two highs and lows, plus whether price has already broken the last swing."""
    hs, ls = sw[sw.type == "H"], sw[sw.type == "L"]
    if len(hs) < 2 or len(ls) < 2:
        return {"tag": "Not enough swings", "tone": "info", "summary": "Not enough confirmed swings yet."}
    h1, h2, l1, l2 = hs.price.iloc[-2], hs.price.iloc[-1], ls.price.iloc[-2], ls.price.iloc[-1]
    hh, hl = h2 > h1, l2 > l1
    base = ("Bullish" if hh and hl else "Bearish" if not hh and not hl else
            "Mixed · range expanding" if hh and not hl else "Mixed · range narrowing")
    usd = lambda x: f"${x:,.0f}"
    parts = [f"Last two swing highs {usd(h1)} → {usd(h2)} ({'higher high' if hh else 'lower high'})",
             f"last two swing lows {usd(l1)} → {usd(l2)} ({'higher low' if hl else 'lower low'})"]
    brk = ""
    if close < l2:
        brk = f"Price {usd(close)} is below the last swing low {usd(l2)}: structure broken to the downside."
        base = "Bearish" if base != "Bullish" else "Bullish → breaking down"
    elif close > h2:
        brk = f"Price {usd(close)} is above the last swing high {usd(h2)}: structure broken to the upside."
        base = "Bullish" if base != "Bearish" else "Bearish → breaking up"
    else:
        brk = f"Price {usd(close)} is inside the last swing range {usd(l2)}–{usd(h2)}."
    tone = "bull" if base.startswith("Bullish") and "breaking" not in base or base.endswith("breaking up") else \
           "bear" if base.startswith("Bearish") and "breaking" not in base or base.endswith("breaking down") else "info"
    seq = " · ".join(sw.label.iloc[-6:])
    return {"tag": base, "tone": tone, "summary": "; ".join(parts) + ". " + brk, "sequence": seq,
            "last_high": float(h2), "last_low": float(l2)}


def build(h: pd.DataFrame, features: pd.DataFrame, part_scores: dict | None = None) -> dict:
    """Chart data, tag and plain-English thesis per timeframe. `features` is core.features (hourly, open-time index);
    `part_scores` maps part id -> latest v1 score."""
    out = {}
    frow = features.iloc[-1].to_dict()
    part_scores = part_scores or {}
    close = float(h.close.iloc[-1])
    for key, cfg in TF.items():
        b = bars(h, cfg["rule"])
        sw = swings(b, cfg["n"])
        view = b.iloc[-cfg["bars"]:]
        sw_v = sw[sw.t >= view.index[0]]
        cls = classify(sw, close)
        # indicator lines: the meter's own hourly series, read at each bar's last hourly candle
        step = pd.Timedelta(weeks=1) if cfg["rule"].startswith("W") else pd.Timedelta(cfg["rule"])
        ends = (view.index + step - pd.Timedelta(hours=1)).map(lambda t: min(t, features.index[-1]))
        lines = {}
        for name, col in cfg["lines"].items():
            s = features[col].reindex(pd.DatetimeIndex(ends), method="ffill")
            lines[name] = [None if not np.isfinite(v) else round(float(v), 2) for v in s.to_numpy()]
        out[key] = {
            "part": cfg["part"], "label": cfg["label"], "pivot_bars": cfg["n"],
            "candles": [[int(t.timestamp()), round(r.open, 2), round(r.high, 2), round(r.low, 2), round(r.close, 2), bool(r.forming)]
                        for t, r in view.iterrows()],
            "swings": [{"t": int(r.t.timestamp()), "price": round(r.price, 2), "type": r.type, "label": r.label}
                       for r in sw_v.itertuples()],
            "lines": lines, **cls,
            "thesis": thesis(key, h, frow, part_scores.get(cfg["part"], 0.0), cls),
        }
    return out


# ---------------------------------------------------------------- plain-English thesis per timeframe
LOOKBACK = {"long": ("26 weeks", pd.Timedelta(weeks=26)), "medium": ("60 days", pd.Timedelta(days=60)),
            "short": ("10 days", pd.Timedelta(days=10))}
PART_W = {"A": 25, "B": 25, "C": 25}


def _usd(x): return f"${x:,.0f}"


def _ago(td: pd.Timedelta) -> str:
    d = td.total_seconds() / 86400
    return f"{d / 7:.0f} weeks" if d >= 21 else f"{d:.0f} days" if d >= 2 else f"{d * 24:.0f} hours"


def move_stats(h: pd.DataFrame, span: pd.Timedelta) -> dict:
    """Peak (or trough) in the lookback, the move since, and the biggest counter-move along the way."""
    w = h[h.index > h.index[-1] - span]
    c = float(h.close.iloc[-1])
    tp, pk = w.high.idxmax(), float(w.high.max())
    tt, tr = w.low.idxmin(), float(w.low.min())
    down = tp > tt or (c / pk - 1) < -(c / tr - 1)  # which extreme is the story
    if down:
        seg = w.loc[tp:]
        bounce = float((seg.high / seg.low.cummin() - 1).max())
        return {"dir": "down", "ext": pk, "ext_t": tp, "chg": c / pk - 1, "counter": bounce,
                "age": h.index[-1] - tp, "low_since": float(seg.low.min())}
    seg = w.loc[tt:]
    dip = float((seg.low / seg.high.cummax() - 1).min())
    return {"dir": "up", "ext": tr, "ext_t": tt, "chg": c / tr - 1, "counter": dip,
            "age": h.index[-1] - tt, "high_since": float(seg.high.max())}


def flips(key: str, f: dict, close: float) -> list[dict]:
    """Price levels (today's values) at which this part's inputs turn from bearish to bullish or back."""
    pts = lambda n: round(50 * 25 / 100 * 2 / n, 1)  # meter points one +-1 input is worth in v1
    L = []
    add = lambda name, inp, level, worth, note="": L.append(
        {"what": name, "input": inp, "level": float(level), "dist": float(level / close - 1),
         "met": bool(close > level), "points": worth, "note": note}) if level and np.isfinite(level) else None
    if key == "long":
        add("Close above the 20-week SMA", "A3", f["sma140"], pts(4))
        add("Close above the 200-day SMA", "A1", f["sma200"], pts(4))
        add("Close above the daily Ichimoku cloud", "A4", f["cloud_top"], pts(4), "half the gain once price is inside the cloud, all of it above")
    elif key == "medium":
        add("Close above the 21-day EMA", "B5", f["ema21"], pts(5))
        add("Close above the 30-day VWAP", "B4", f["vwap"], pts(5))
        add("Price above where it was 28 days ago", "B1", close / (1 + f["m28"]), pts(5), "scales in gradually")
        add("Price above where it was 84 days ago", "B2", close / (1 + f["r84"]), pts(5), "scales in gradually")
    else:
        add("Price above where it was 7 days ago", "C3", close / (1 + f["r7"]), round(pts(3), 1), "scales in gradually")
        add("4h close above the 4h cloud", "C1", f["cloud4_top"], round(pts(3) / 2, 1), "half of C1")
        add("Price above the 4h Kijun (Tenkan/Kijun turn)", "C1", f["kij4"], round(pts(3) / 2, 1), "half of C1; approximate")
    return sorted(L, key=lambda x: x["level"])


def thesis(key: str, h: pd.DataFrame, f: dict, part_score: float, cls: dict) -> dict:
    close = float(h.close.iloc[-1])
    span_txt, span = LOOKBACK[key]
    ms = move_stats(h, span)
    name = {"long": "Long term", "medium": "Medium term", "short": "Short term"}[key]
    verdict = "Bullish" if part_score >= 0.5 else "Bearish" if part_score <= -0.5 else "Mixed"
    when = ms["ext_t"].strftime("%-d %b")
    if ms["dir"] == "down":
        story = (f"ETH is down {abs(ms['chg']) * 100:.0f}% from its {_usd(ms['ext'])} high on {when} "
                 f"({_ago(ms['age'])} ago), and the biggest bounce since was only +{ms['counter'] * 100:.0f}%.")
    else:
        story = (f"ETH is up {ms['chg'] * 100:.0f}% from its {_usd(ms['ext'])} low on {when} "
                 f"({_ago(ms['age'])} ago), and the deepest pullback since was {ms['counter'] * 100:.0f}%.")
    ctx = {
        "long": lambda: (f"Price is {abs(close / f['sma200'] - 1) * 100:.0f}% {'below' if close < f['sma200'] else 'above'} its 200-day average and "
                         f"{abs(close / f['sma140'] - 1) * 100:.0f}% {'below' if close < f['sma140'] else 'above'} its 20-week average; "
                         f"the 50-day average is {'falling' if f['sma50'] < f['sma50_prev'] else 'rising'} "
                         f"({(f['sma50'] / f['sma50_prev'] - 1) * 100:+.1f}% over 10 days)."),
        "medium": lambda: (f"Price is {'below' if close < f['ema21'] else 'above'} its 21-day EMA ({_usd(f['ema21'])}) and 30-day VWAP ({_usd(f['vwap'])}); "
                           f"the 20-day EMA is {'below' if f['ema20'] < f['ema50'] else 'above'} the 50-day. 28-day return {f['m28'] * 100:+.0f}%, 84-day {f['r84'] * 100:+.0f}%."),
        "short": lambda: (f"On the 4h chart the fast EMA is {'below' if f['e12_4h'] < f['e21_4h'] else 'above'} the slow one and price is "
                          f"{'below' if f['close4'] < f['cloud4_bot'] else 'above' if f['close4'] > f['cloud4_top'] else 'inside'} the 4h cloud; 7-day return {f['r7'] * 100:+.1f}%."),
    }[key]()
    fl = flips(key, f, close)
    todo = [x for x in fl if not x["met"]]
    done = [x for x in fl if x["met"]]
    sw_hi = cls.get("last_high")
    lc = lambda t: t[0].lower() + t[1:]
    hard = [x for x in todo if "gradually" not in x["note"]]
    soft = [x for x in todo if "gradually" in x["note"]]
    if verdict != "Bullish" and todo:
        first = todo[0]
        hold = ms.get("low_since")
        parts_ = [f"First sign of a turn: {lc(first['what'])} at {_usd(first['level'])} ({first['dist'] * 100:+.0f}% from here)."]
        conv = (hard or todo)[-1]
        sw_ok = sw_hi and sw_hi > conv["level"] and sw_hi <= conv["level"] * 1.3
        parts_.append(f"A convincing reversal: hold above the {_usd(hold)} low, " if hold and hold < close else "A convincing reversal: ")
        parts_[-1] += (f"clear every level up to {_usd(conv['level'])} ({conv['dist'] * 100:+.0f}%)"
                       + (f", then make a higher high above the last swing high {_usd(sw_hi)} ({(sw_hi / close - 1) * 100:+.0f}%)" if sw_ok else "") + ".")
        soft = [x for x in soft if x["level"] > conv["level"]]
        if soft and hard:
            parts_.append("The return-based inputs only turn positive above " + " and ".join(
                f"{_usd(x['level'])} ({x['dist'] * 100:+.0f}%)" for x in soft) + ", so this part stays partly negative for a while even in a recovery.")
        if key == "long" and f["sma50"] < f["sma50_prev"]:
            parts_.append("The averages are still falling, so these levels come down a little every hour.")
        hyp = " ".join(parts_)
    elif verdict == "Bullish" and done:
        lo = cls.get("last_low")
        hyp = (f"It stays bullish while price holds above these levels; the first warning would be a close back below "
               f"{_usd(max(x['level'] for x in done))}" + (f", and a break of the last swing low {_usd(lo)} would end the uptrend structure." if lo else "."))
    elif verdict == "Bullish":
        hyp = "Bullish on its inputs; watch the last swing low for the first sign of trouble."
    else:
        hyp = "Price is already above every flip level; the part needs time for the slower inputs to catch up."
    return {"verdict": verdict, "headline": f"{name} is {verdict.lower()}", "story": story, "context": ctx,
            "hypothesis": hyp, "flips": fl, "lookback": span_txt,
            "extreme": {"t": int(ms["ext_t"].timestamp()), "price": ms["ext"], "dir": ms["dir"]}}
