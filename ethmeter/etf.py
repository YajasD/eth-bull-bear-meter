"""ETF flows section: latest day, rolling 7/30-day totals, comparison with earlier 30-day windows,
streak, a plain-English trend summary and the daily series for the chart. Deterministic, no lookahead
beyond what the data already holds (it describes the latest complete day in the table)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import core


def _m(x: float) -> str:
    return ("+\u2060" if x > 0 else "−\u2060" if x < 0 else "") + (f"${abs(x):,.0f}m" if abs(x) >= 100 else f"${abs(x):,.1f}m")


def _k(x: float) -> str:
    return ("+\u2060" if x > 0 else "−\u2060" if x < 0 else "") + f"{abs(x) / 1000:,.1f}k\u00a0ETH"


def _window(f: pd.Series, fe: pd.Series, end: pd.Timestamp, start_days: int, end_days: int = 0) -> dict:
    """Calendar window (end - start_days, end - end_days]."""
    sel = (f.index > end - pd.Timedelta(days=start_days)) & (f.index <= end - pd.Timedelta(days=end_days))
    return {"usd": round(float(f[sel].sum()), 1), "eth": round(float(fe[sel].sum()), 0), "days": int(sel.sum())}


def _pace(now: float, before: float) -> str:
    """How the latest 30 days compare with the 30 days before, in words."""
    if now < 0 <= before:
        return "flows have turned negative"
    if now > 0 >= before:
        return "flows have turned positive"
    if now == 0 or before == 0:
        return "little has changed"
    r = abs(now) / abs(before)
    side = "selling" if now < 0 else "buying"
    if r < 0.5:
        return f"{side} has slowed sharply"
    if r < 0.8:
        return f"{side} has eased"
    if r <= 1.25:
        return f"{side} is running at about the same pace"
    if r <= 2:
        return f"{side} has picked up"
    return f"{side} has accelerated sharply"


def summary(flows: pd.Series | None, price: pd.Series | None, scores_row: dict, g_points: float | None,
            g_share: float | None) -> dict | None:
    """flows: daily total net flow, US$m, by US trading date. price: hourly closes (for ETH units)."""
    if flows is None or flows.dropna().empty:
        return None
    f = flows.dropna().sort_index()
    d = core.etf_daily_scores(f, price)
    fe = d.flow_eth
    last = f.index[-1]
    used_from = last + core.ETF_DELAY
    now = pd.Timestamp.now("UTC").tz_localize(None)

    w7, w30 = _window(f, fe, last, 7), _window(f, fe, last, 30)
    p30, p60 = _window(f, fe, last, 60, 30), _window(f, fe, last, 90, 60)
    avg = lambda w: w["usd"] / w["days"] if w["days"] else 0.0
    streak, cum, cum_eth = int(d.streak.iloc[-1]), float(d.cum.iloc[-1]), float(d.cum_eth.iloc[-1])

    # trend label from ETH amounts (what the meter scores), so it never contradicts part G
    n30, b30 = w30["eth"], p30["eth"]
    if n30 < 0:
        label = "Outflows" + (", easing" if b30 < 0 and abs(n30) < 0.8 * abs(b30) else
                              ", accelerating" if b30 < 0 and abs(n30) > 1.25 * abs(b30) else
                              ", turning negative" if b30 > 0 else "")
        tone = "bear"
    elif n30 > 0:
        label = "Inflows" + (", fading" if b30 > 0 and n30 < 0.8 * b30 else
                             ", accelerating" if b30 > 0 and n30 > 1.25 * b30 else
                             ", turning positive" if b30 < 0 else "")
        tone = "bull"
    else:
        label, tone = "Flat", "info"

    sents = [f"The latest complete day, {last:%a %-d %b}, was {_m(f.iloc[-1])} ({_k(fe.iloc[-1])})."]
    sents.append(f"Over the last 7 days ETFs saw {_m(w7['usd'])} net, and {_m(w30['usd'])} over the last 30 days "
                 f"({w30['days']} trading days).")
    pace_usd, pace_eth = _pace(w30["usd"], p30["usd"]), _pace(w30["eth"], p30["eth"])
    sents.append(f"Compared with the 30 days before ({_m(p30['usd'])}), {pace_usd}"
                 + (f" in dollars, but in ETH terms "
                    + (f"it {pace_eth.split(' ', 1)[1]}" if pace_eth.split(' ', 1)[0] == pace_usd.split(' ', 1)[0] else pace_eth)
                    + f" ({_k(w30['eth'])} vs {_k(p30['eth'])}), because the price {'fell' if (price is not None and len(price) and price.iloc[-1] < price.iloc[-1 - min(len(price) - 1, 30 * 24)]) else 'rose'}" if pace_eth != pace_usd and price is not None else "")
                 + (f"; the 30 days before that were {_m(p60['usd'])}." if p60["days"] else "."))
    a7, a30 = avg(w7), avg(w30)
    if w7["days"] and w30["days"] and a30 != 0:
        if np.sign(a7) != np.sign(a30) and abs(a7) >= 5:
            sents.append(f"This week has gone the other way: {_m(a7)} a day against a 30-day average of {_m(a30)}.")
        elif abs(a7) < 0.5 * abs(a30):
            sents.append(f"This week is quieter: {_m(a7)} a day against a 30-day average of {_m(a30)}.")
        elif abs(a7) > 1.5 * abs(a30):
            sents.append(f"This week is heavier: {_m(a7)} a day against a 30-day average of {_m(a30)}.")
    if abs(streak) >= 2:
        sents.append(f"Current streak: {abs(streak)} trading days of {'outflows' if streak < 0 else 'inflows'} "
                     f"({_m(cum)}, {_k(cum_eth)}).")
    else:
        sents.append("No streak right now: the last few days have been mixed.")

    g1, g2 = scores_row.get("G1"), scores_row.get("G2")
    counted = now >= used_from
    meter = {"G1": None if g1 is None or pd.isna(g1) else round(float(g1), 2),
             "G2": None if g2 is None or pd.isna(g2) else round(float(g2), 3),
             "points": None if g_points is None else round(float(g_points), 1),
             "share": None if g_share is None else round(float(g_share) * 100, 1),
             "max_points": None if g_share is None else round(50 * float(g_share), 1)}
    return {
        "label": label, "tone": tone, "text": " ".join(sents),
        "latest": {"date": str(last.date()), "usd": round(float(f.iloc[-1]), 1), "eth": round(float(fe.iloc[-1]), 0),
                   "counted_from": used_from.strftime("%Y-%m-%dT%H:%M:%SZ"), "counted": bool(counted)},
        "w7": w7, "w30": w30, "prev30": p30, "prev60": p60,
        "avg7": round(a7, 1), "avg30": round(a30, 1),
        "since_launch": {"usd": round(float(f.sum()), 1), "since": str(f.index[0].date())},
        "streak": {"days": streak, "usd": round(cum, 1), "eth": round(cum_eth, 0)},
        "meter": meter,
        "daily": [[str(t.date()), round(float(v), 1)] for t, v in f.iloc[-90:].items()],
    }
