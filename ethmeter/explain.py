"""Plain-English value text and one-line reason for each input, from one row of features + scores."""
from __future__ import annotations

import math

import pandas as pd

from .core import E_SIGNS


def _usd(x): return f"${x:,.2f}" if x < 100 else f"${x:,.0f}"
def _pct(x, d=1): return f"{x * 100:+.{d}f}%".replace("-", "−")
def _gap(c, ref): return (c / ref - 1) if ref else math.nan
def _m(x): return ("+" if x > 0 else "−" if x < 0 else "") + f"${abs(x):,.0f}m"


def _k(x): return ("+" if x > 0 else "−" if x < 0 else "") + f"{abs(x) / 1000:,.1f}k ETH"


def _ok(*xs): return all(x is not None and isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


def _above(c, ref, name, horizon):
    g = _gap(c, ref)
    side = "above" if g > 0 else "below"
    tone = {"long": ("long-term uptrend", "long-term downtrend"),
            "mid": ("medium-term buyers in control", "medium-term sellers in control")}[horizon]
    return (f"Close {_usd(c)} vs {name} {_usd(ref)}",
            f"Price is {abs(g) * 100:.0f}% {side} its {name} — {tone[0] if g > 0 else tone[1]}")


def _ret(r, days, scale):
    word = "up" if r > 0 else "down"
    strength = "strongly" if abs(r) > scale else "mildly" if abs(r) < scale / 3 else ""
    return f"{days}-day return {_pct(r)}", f"ETH is {strength + ' ' if strength else ''}{word} {abs(r) * 100:.1f}% over {days} days"


def _cmp(a, b):
    return ">" if a > b else "<" if a < b else "="


def current(f: dict) -> dict[str, str]:
    """'Current value' column: the last hourly close (or the indicator's live value) compared with
    its reference level, with the change in brackets where it applies."""
    g = lambda k: f.get(k)
    c = g("close")
    vs = lambda ref, tag: f"{_usd(c)} {_cmp(c, ref)} {_usd(ref)} ({tag})"
    ago = lambda r, n: f"{_usd(c)} vs {_usd(c / (1 + r))} {n}d ago ({_pct(r)})"
    out = {}
    if _ok(g("sma200")): out["A1"] = vs(g("sma200"), "200-day SMA")
    if _ok(g("sma50"), g("sma50_prev")):
        a, b = g("sma50"), g("sma50_prev")
        out["A2"] = f"{_usd(c)} (SMA50 {_usd(a)} {_cmp(a, b)} {_usd(b)} 10d ago, {_pct(a / b - 1)})"
    if _ok(g("sma140")): out["A3"] = vs(g("sma140"), "20-week SMA")
    if _ok(g("cloud_top"), g("cloud_bot")):
        top, bot = g("cloud_top"), g("cloud_bot")
        op = ">" if c > top else "<" if c < bot else "inside"
        out["A4"] = f"{_usd(c)} {op} cloud {_usd(bot)}–{_usd(top)}"
    if _ok(g("m28")): out["B1"] = ago(g("m28"), 28)
    if _ok(g("r84")): out["B2"] = ago(g("r84"), 84)
    if _ok(g("ema20"), g("ema50")):
        out["B3"] = f"EMA20 {_usd(g('ema20'))} {_cmp(g('ema20'), g('ema50'))} EMA50 {_usd(g('ema50'))}"
    if _ok(g("vwap")): out["B4"] = vs(g("vwap"), "30-day VWAP")
    if _ok(g("ema21")): out["B5"] = vs(g("ema21"), "21-day EMA")
    if _ok(g("ten4"), g("kij4"), g("close4"), g("cloud4_top"), g("cloud4_bot")):
        c4, top, bot = g("close4"), g("cloud4_top"), g("cloud4_bot")
        op = ">" if c4 > top else "<" if c4 < bot else "inside"
        out["C1"] = (f"Tenkan {_usd(g('ten4'))} {_cmp(g('ten4'), g('kij4'))} Kijun {_usd(g('kij4'))}; "
                     f"4h close {_usd(c4)} {op} cloud {_usd(bot)}–{_usd(top)}")
    if _ok(g("e12_4h"), g("e21_4h")):
        out["C2"] = f"EMA12 {_usd(g('e12_4h'))} {_cmp(g('e12_4h'), g('e21_4h'))} EMA21 {_usd(g('e21_4h'))}"
    if _ok(g("r7")): out["C3"] = ago(g("r7"), 7)
    if _ok(g("vol7"), g("vol30"), g("r7")):
        out["D1"] = f"7d vol {g('vol7') / g('vol30'):.2f}× 30d avg ({'>' if g('vol7') > g('vol30') else '<'}); 7d {_pct(g('r7'))}"
    if _ok(g("hi20"), g("lo20")):
        hi, lo = int(g("hi20_hit") or 0), int(g("lo20_hit") or 0)
        tag = "new high & low in 5d" if hi and lo else "new high in 5d" if hi else "new low in 5d" if lo else "no new extreme in 5d"
        out["D2"] = f"{_usd(c)} in 20d range {_usd(g('lo20'))}–{_usd(g('hi20'))} ({tag})"
    if _ok(g("dd90"), g("hi90")):
        out["E"] = f"{_usd(c)} vs 90d high {_usd(g('hi90'))} ({_pct(g('dd90'), 0)}); {sum(1 for k in E_SIGNS if f.get(k))}/6 signs"
    if _ok(g("etf_streak"), g("etf_cum"), g("etf_cum_eth")):
        n = int(g("etf_streak"))
        out["G1"] = (f"{abs(n)} days of {'outflows' if n < 0 else 'inflows'}: {_k(g('etf_cum_eth'))} ({_m(g('etf_cum'))})"
                     if abs(n) >= 2 else "No streak") + (f"; last day {_k(g('etf_flow_eth'))}" if _ok(g("etf_flow_eth")) else "")
    else:
        out["G1"] = "No data"
    out["G2"] = (f"{_k(g('etf_sum5_eth'))} ({_m(g('etf_sum5'))}) over 5 trading days" if _ok(g("etf_sum5_eth"), g("etf_sum5")) else "No data")
    ft = g("fg_time")
    when = f" · read {pd.Timestamp(ft):%-d %b %H:%M} UTC" if ft is not None and pd.notna(ft) else ""
    out["F1"] = ((f"{g('fg'):.0f} / 100" + (" (fresh greed spike)" if g("fg_fresh") else "") + when) if _ok(g("fg")) else "No data")
    if _ok(g("f24")):
        p = g("f24_pct")
        out["F2"] = f"{g('f24') * 100:.4f}% / 8h vs ~0.01% neutral" + (f" ({p:.0f}th pct of 1y)" if _ok(p) else "")
    else:
        out["F2"] = "No data"
    return out


def describe(f: dict, s: dict) -> dict[str, tuple[str, str]]:
    """id -> (detail text, reason). f = feature row, s = score row (plain dicts)."""
    c = f["close"]
    out = {}
    if _ok(f["sma200"]): out["A1"] = _above(c, f["sma200"], "200-day SMA", "long")
    if _ok(f["sma50"], f["sma50_prev"]):
        ch = _gap(f["sma50"], f["sma50_prev"])
        out["A2"] = (f"50-day SMA {_usd(f['sma50'])}, {ch * 100:+.1f}% vs 10 days ago",
                     f"The 50-day average is {'rising' if ch > 0 else 'falling'} — trend {'improving' if ch > 0 else 'deteriorating'}")
    if _ok(f["sma140"]): out["A3"] = _above(c, f["sma140"], "20-week SMA", "long")
    if _ok(f["cloud_top"], f["cloud_bot"]):
        pos = "above" if c > f["cloud_top"] else "below" if c < f["cloud_bot"] else "inside"
        out["A4"] = (f"Daily cloud {_usd(f['cloud_bot'])}–{_usd(f['cloud_top'])}",
                     {"above": "Price is above the daily Ichimoku cloud — bullish structure",
                      "below": "Price is below the daily Ichimoku cloud — bearish structure",
                      "inside": "Price is inside the daily cloud — undecided"}[pos])
    if _ok(f["m28"]): out["B1"] = _ret(f["m28"], 28, 0.15)
    if _ok(f["r84"]): out["B2"] = _ret(f["r84"], 84, 0.30)
    if _ok(f["ema20"], f["ema50"]):
        up = f["ema20"] > f["ema50"]
        out["B3"] = (f"EMA20 {_usd(f['ema20'])} vs EMA50 {_usd(f['ema50'])}",
                     f"Fast average is {'above' if up else 'below'} the slow one — {'uptrend' if up else 'downtrend'} on the daily scale")
    if _ok(f["vwap"]): out["B4"] = _above(c, f["vwap"], "30-day VWAP", "mid")
    if _ok(f["ema21"]): out["B5"] = _above(c, f["ema21"], "21-day EMA", "mid")
    if _ok(f["tk4"], f["cloud4"]):
        tk = "Tenkan above Kijun" if f["tk4"] > 0 else "Tenkan below Kijun"
        cl = {1: "above", -1: "below", 0: "inside"}[int(f["cloud4"])]
        out["C1"] = (f"4h: {tk}, price {cl} cloud",
                     f"4h momentum {'up' if f['tk4'] > 0 else 'down'} and price {cl} the 4h cloud")
    if _ok(f["e12_4h"], f["e21_4h"]):
        up = f["e12_4h"] > f["e21_4h"]
        out["C2"] = (f"4h EMA12 {_usd(f['e12_4h'])} vs EMA21 {_usd(f['e21_4h'])}",
                     f"Short-term 4h trend is {'up' if up else 'down'}")
    if _ok(f["r7"]): out["C3"] = _ret(f["r7"], 7, 0.08)
    if _ok(f["vol7"], f["vol30"]):
        hot = f["vol7"] > f["vol30"]
        ratio = f["vol7"] / f["vol30"]
        out["D1"] = (f"7d volume {ratio:.2f}× the 30d average",
                     (f"Heavy volume is backing the {'rise' if f['r7'] > 0 else 'fall'}" if hot
                      else "Volume is below average — the move lacks conviction"))
    hi, lo = int(f["hi20_hit"]), int(f["lo20_hit"])
    out["D2"] = ("New 20-day " + ("high and low" if hi and lo else "high" if hi else "low" if lo else "high/low: none") + " in last 5 days",
                 "Fresh 20-day high — buyers pushing" if hi and not lo else
                 "Fresh 20-day low — sellers pushing" if lo and not hi else
                 "Both a new high and low — choppy" if hi and lo else "No new 20-day extreme — range-bound")
    signs = [k for k in E_SIGNS if f.get(k)]
    if _ok(f["dd90"]):
        deep = f["dd90"] < -0.25
        out["E"] = (f"{abs(f['dd90']) * 100:.0f}% below 90-day high; {len(signs)}/6 signs",
                    (f"Deep drawdown with {len(signs)} of 6 bottoming signs" + (f" ({', '.join(signs)})" if signs else "")
                     + ("" if len(signs) >= 2 else "; v2 needs 2+ signs to count part E")
                     if deep else "Not in a deep drawdown (needs >25% below the 90-day high) — reversal part inactive"))
    if _ok(f.get("etf_streak")):
        sc1 = s.get("G1")
        out["G1"] = ("ETF streak", "Sustained ETF selling (3+ days, 60k+ ETH): institutions are exiting" if sc1 == -1 else
                     "ETF selling for 2+ days (40k+ ETH): watch for a streak" if sc1 == -0.5 else
                     "Sustained ETF buying (3+ days, 60k+ ETH): institutions are adding" if sc1 == 1 else
                     "ETF buying for 2+ days (40k+ ETH)" if sc1 == 0.5 else
                     "No meaningful ETF streak either way" if _ok(sc1) else "ETF data stale — not scored")
    else:
        out["G1"] = ("No data", "ETF flow data unavailable — not scored")
    if _ok(f.get("etf_sum5_eth")):
        x = f["etf_sum5_eth"]
        out["G2"] = ("5-day flow", (f"Net {'selling' if x < 0 else 'buying'} of {_k(x)} over 5 trading days — "
                     + ("heavy" if abs(x) >= 120_000 else "moderate" if abs(x) >= 40_000 else "light")) if _ok(s.get("G2")) else "ETF data stale — not scored")
    else:
        out["G2"] = ("No data", "ETF flow data unavailable — not scored")
    if _ok(f.get("fg")):
        v = f["fg"]
        out["F1"] = (f"Fear & Greed {v:.0f}" + (" (fresh spike)" if f.get("fg_fresh") else ""),
                     "First jump into greed — short-term top risk" if s.get("F1") == -1 else
                     "Sustained extreme greed — crowded" if s.get("F1") == -0.5 else
                     "Extreme fear — mildly bullish historically" if s.get("F1") == 0.5 else
                     "Sentiment not at an extreme — no signal")
    elif f.get("fg_today") is not None:
        out["F1"] = ("Starting", "First ethereumfear.com reading stored today; F1 is scored from tomorrow (each day's reading is used the next day)")
    else:
        out["F1"] = ("No data", "Fear & Greed unavailable or stale — not scored")
    if _ok(f.get("f24")):
        p = f.get("f24_pct")
        pt = f", {p:.0f}th pct of 1y" if _ok(p) else ""
        sc = s.get("F2")
        out["F2"] = (f"Funding {f['f24'] * 100:.4f}%/8h (24h avg{pt})",
                     "Crowded longs (context only: historically came with uptrends)" if sc == -1 else
                     "Longs paying up (context only, not scored)" if sc == -0.5 else
                     "Crowded shorts (context only, not scored)" if sc == 1 else
                     "Shorts paying in a selloff (context only, not scored)" if sc == 0.5 else
                     "Funding near neutral (~0.01%) — shown for context, not scored")
    else:
        out["F2"] = ("No data", "Funding unavailable or stale — not scored")
    return out


# ---------------------------------------------------------------- "what changed" between two hours
_FLIP = {  # input -> (phrase when it improved, phrase when it worsened)
    "A1": ("close moved above the 200-day SMA", "close fell below the 200-day SMA"),
    "A2": ("50-day SMA turned up", "50-day SMA turned down"),
    "A3": ("close moved above the 20-week SMA", "close fell below the 20-week SMA"),
    "A4": ("price rose into/above the daily cloud", "price fell into/below the daily cloud"),
    "B3": ("20-day EMA crossed above the 50-day", "20-day EMA crossed below the 50-day"),
    "B4": ("close moved above the 30-day VWAP", "close fell below the 30-day VWAP"),
    "B5": ("close moved above the 21-day EMA", "close fell below the 21-day EMA"),
    "C1": ("4h Ichimoku turned up (Tenkan/Kijun or cloud)", "4h Ichimoku turned down (Tenkan/Kijun or cloud)"),
    "C2": ("4h EMA 12 crossed above 21", "4h EMA 12 crossed below 21"),
    "D1": ("volume started confirming the move up", "volume started confirming the move down"),
    "D2": ("new 20-day high", "new 20-day low"),
    "F1": ("Fear & Greed moved to a bullish extreme", "Fear & Greed moved to a bearish extreme"),
    "F2": ("funding showed crowded shorts", "funding showed crowded longs"),
    "G1": ("ETF inflow streak", "ETF outflow streak"),
}
_RET = {"B1": ("m28", "28-day return"), "B2": ("r84", "84-day return"), "C3": ("r7", "7-day return")}


def input_change(k: str, s0: float, s1: float, f0: dict, f1: dict) -> str:
    if k in _RET:
        col, name = _RET[k]
        return f"{name} {f0[col] * 100:+.1f}% → {f1[col] * 100:+.1f}%"
    if k == "E":
        n0 = sum(1 for e in E_SIGNS if f0.get(e)); n1 = sum(1 for e in E_SIGNS if f1.get(e))
        return f"reversal signs {n0}/6 → {n1}/6" + ("" if f1.get("dd90", 0) < -0.25 else " (not in a deep drawdown)")
    if k == "G2":
        return f"5-day ETF flow {_k(f0.get('etf_sum5_eth', 0))} → {_k(f1.get('etf_sum5_eth', 0))}"
    st = _STATE.get(k)
    if st:
        return f"{st(s0)} → {st(s1)}"
    if abs(s0) == 1 and abs(s1) == 1:
        up, down = _FLIP.get(k, (f"{k} improved", f"{k} worsened"))
        return up if s1 > s0 else down
    return f"{k} {s0:+.1f} → {s1:+.1f}"


def _c1_state(x):
    return {1.0: "4h: TK up, above cloud", 0.5: "4h: mixed, leaning up", 0.0: "4h: mixed", -0.5: "4h: mixed, leaning down",
            -1.0: "4h: TK down, below cloud"}.get(round(x * 2) / 2, f"{x:+.1f}")


_STATE = {
    "A4": lambda x: {1: "above daily cloud", 0: "inside daily cloud", -1: "below daily cloud"}.get(int(round(x)), f"{x:+.1f}"),
    "C1": _c1_state,
    "D1": lambda x: {1: "volume confirms the rise", 0: "volume not confirming", -1: "volume confirms the fall"}.get(int(round(x)), f"{x:+.1f}"),
    "D2": lambda x: {1: "fresh 20-day high", 0: "no new 20-day extreme", -1: "fresh 20-day low"}.get(int(round(x)), f"{x:+.1f}"),
    "F1": lambda x: {-1.0: "greed spike", -0.5: "extreme greed", 0.0: "no F&G signal", 0.5: "extreme fear"}.get(x, f"{x:+.1f}"),
    "F2": lambda x: {-1.0: "crowded longs", -0.5: "longs paying up", 0.0: "funding neutral", 0.5: "shorts paying", 1.0: "crowded shorts"}.get(x, f"{x:+.1f}"),
    "G1": lambda x: {-1.0: "ETF outflow streak", -0.5: "2-day ETF outflows", 0.0: "no ETF streak", 0.5: "2-day ETF inflows", 1.0: "ETF inflow streak"}.get(x, f"{x:+.1f}"),
}


def what_changed(t0: dict, t1: dict, part_pts0: dict, part_pts1: dict, names: dict) -> dict:
    """t0/t1: {'f': features, 's': scores} rows at the two hours. part_pts: part -> meter points (None if not counted)."""
    rows = []
    for p in part_pts1:
        a, b = part_pts0.get(p), part_pts1.get(p)
        if a is None and b is None:
            continue
        d = (b or 0.0) - (a or 0.0)
        ins = []
        for k in [k for k in t1["s"] if k[:1] == p and (len(k) <= 2) and k in t1["s"]]:
            s0, s1 = t0["s"].get(k), t1["s"].get(k)
            if s0 is None or s1 is None or not _ok(s0, s1) or abs(s1 - s0) < 0.25:
                continue
            ins.append({"id": k, "from": round(float(s0), 2), "to": round(float(s1), 2), "what": input_change(k, s0, s1, t0["f"], t1["f"])})
        note = ("started counting" if a is None else "stopped counting" if b is None else "")
        rows.append({"part": p, "name": names[p], "points": round(d, 1), "note": note, "inputs": ins})
    rows.sort(key=lambda r: -abs(r["points"]))
    big = [r for r in rows if abs(r["points"]) >= 1.0]
    if not big:
        summary = headline = "Little changed: no part moved more than a point."
    else:
        r = big[0]
        verb = "turned up" if r["points"] > 0 else "turned down"
        detail = "; ".join(x["what"] for x in r["inputs"][:3])
        headline = f"Mostly {r['name'].lower()}: {r['points']:+.1f} pts" + (f", plus {big[1]['name'].lower()} {big[1]['points']:+.1f}" if len(big) > 1 else "")
        summary = f"{r['name']} {verb} ({r['points']:+.1f} pts)" + (f": {detail}" if detail else "")
        if len(big) > 1:
            summary += "; also " + ", ".join(f"{x['name'].lower()} {x['points']:+.1f}" for x in big[1:3])
    return {"headline": headline, "summary": summary, "parts": rows}
