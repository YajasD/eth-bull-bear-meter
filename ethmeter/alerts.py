"""Alert conditions (section 5 of the spec) as boolean hourly series, plus event extraction.
An alert FIRES on the rising edge of its condition (with a 24h cooldown) and stays ACTIVE while it holds."""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFS = {
    "bottom_watch": dict(title="Bottom watch (confirmed reversal)", tone="bull", confidence="Low-medium (small sample)",
                         trigger="Meter v1 ≤ 20 and reversal score E ≥ 0.5",
                         evidence="Downtrend with 3+ bottoming signs. Backtest Jul 2021–Dec 2026: buy next open, sell at meter ≥ 60, −10% stop → 10 trades, 70% won, +11.9%/yr, max DD −24%. Early-reversal recipe alone: 15 cases, avg +9.7% over 30d."),
    "capitulation": dict(title="Capitulation candle", tone="bull", confidence="Low",
                         trigger="24h return < −8% on volume > 2× the 30-day daily average, in the last 24h",
                         evidence="Panic selling on heavy volume. Often near short-term lows, but not a buy on its own."),
    "top_watch": dict(title="Top watch (greed spike)", tone="bear", confidence="Low (proxy data)",
                      trigger="F1 = −1: Fear & Greed ≥ 70 in the last 7 days after 10+ days below",
                      evidence="Short-term top risk over the next 1–2 weeks: 5 of 9 first spikes fell 3–9% within a week."),
    "crowded_longs": dict(title="Crowded longs (funding)", tone="info", confidence="Context only",
                          trigger="Funding at the top extreme (≥ 95th percentile of the past year or ≥ 0.05%/8h) for 3+ settlements",
                          evidence="Not a sell signal. On Binance 2020–26, hours at the funding extreme were followed by +10.8% over 30 days on average (66% up): crowded longs came with strong uptrends. Watch it as a sign of leverage, not as a top."),
    "squeeze": dict(title="Shorts paying in a selloff (funding)", tone="info", confidence="Context only",
                    trigger="Funding ≤ 0 during a falling week while meter v1 < 30",
                    evidence="Not a buy signal. On Binance 2020–26, these hours were followed by −0.4% over 30 days on average (46% up)."),
    "long_filter": dict(title="Long filter ON", tone="info", confidence="Medium",
                        trigger="00:00 UTC meter v1 crosses ≥ 60 (ON) / falls < 40 (OFF)",
                        evidence="Backtest long-only when ≥ 60: +15%/yr, max DD −44% vs ETH −0.1%/yr, DD −81%."),
    "tk_cross": dict(title="4h trend signal", tone="info", confidence="Medium-low",
                     trigger="4h Tenkan crosses Kijun with price on the same side of the 4h cloud and of the daily cloud",
                     evidence="Entry signal of the best single system (volatility-sized 40%/vol: +23%/yr, DD −23%)."),
    "etf_outflows": dict(title="ETF outflow streak", tone="bear", confidence="Low-medium (Jul 2024 – Dec 2026 only)",
                         trigger="US spot ETH ETFs: 3+ trading days of net outflows totalling 60k+ ETH (about $150m at $2,500)",
                         evidence="28 streaks since launch: ETH averaged −10.1% over the next 30 days, up only 32% of the time. Worst when the meter still read 40+. Example: 6 Oct 2026 at $2,713 with the meter at 78, the day before it left Bullish (a 2-day warning came on 2 Oct at $2,745)."),
    "etf_inflows": dict(title="ETF inflow streak", tone="bull", confidence="Low (weaker than outflows)",
                        trigger="US spot ETH ETFs: 3+ trading days of net inflows totalling 60k+ ETH",
                        evidence="26 streaks since launch: ETH averaged +1.6% over the next 30 days (up 42%). Supportive in uptrends; inflows during a downtrend (meter < 40) did not stop the fall."),
    "low_no_confirm": dict(title="Low reading without confirmation — not a buy", tone="warn", confidence="Warning",
                           trigger="Meter v1 ≤ 20 and E < 0.5",
                           evidence="Buying ≤ 20 and selling ≥ 80 lost 23%/yr (DD −86%); buying ≤ 20 and selling at 40 lost 21%/yr."),
}


def long_filter(m: pd.Series) -> pd.Series:
    """State from 00:00 UTC readings only (row 23:00 is read at 00:00): ON at >= 60, OFF at < 40, else hold."""
    daily = m[m.index.hour == 23]
    state = pd.Series(np.where(daily >= 60, 1.0, np.where(daily < 40, 0.0, np.nan)), daily.index).ffill().fillna(0)
    return state.reindex(m.index, method="ffill").fillna(0).astype(bool)


def conditions(out: dict) -> pd.DataFrame:
    f, s, m = out["features"], out["scores"], out["m1"]
    tk = f.tk_cross4
    bull = (tk > 0) & (f.cloud4 == 1) & (s.A4 == 1)
    bear = (tk < 0) & (f.cloud4 == -1) & (s.A4 == -1)
    held = lambda b: b.astype(int).rolling(24, min_periods=1).max().astype(bool)  # point event -> visible 24h
    return pd.DataFrame({
        "bottom_watch": (m <= 20) & (s.E >= 0.5),
        "capitulation": f.capit24.astype(bool),
        "top_watch": s.F1 == -1,
        "crowded_longs": s.crowded_long.fillna(0).astype(bool),
        "squeeze": (s.F2 >= 0.5) & (m < 30),
        "long_filter": long_filter(m),
        "tk_cross": held(bull | bear),
        "low_no_confirm": (m <= 20) & (s.E < 0.5),
        "etf_outflows": s.get("G1", pd.Series(np.nan, m.index)) == -1,
        "etf_inflows": s.get("G1", pd.Series(np.nan, m.index)) == 1,
    }, index=m.index), pd.Series(np.where(held(bull), "bullish", np.where(held(bear), "bearish", "")), m.index)


def events(cond: pd.DataFrame, cooldown_h: int = 24) -> list[dict]:
    """Rising edges per alert, skipping re-fires within `cooldown_h` hours of the previous end."""
    out = []
    for name in cond:
        c = cond[name].astype(bool)
        edges = c & ~c.shift(1, fill_value=False)
        ends = ~c & c.shift(1, fill_value=False)
        end_times = c.index[ends]
        prev = None
        for t in c.index[edges]:
            later = end_times[end_times > t]
            stop = later[0] if len(later) else None
            if prev is not None and prev["end"] is not None and (t - prev["end"]) < pd.Timedelta(hours=cooldown_h):
                prev["end"] = stop  # within cooldown: same episode, extend it
                continue
            prev = {"alert": name, "start": t, "end": stop}
            out.append(prev)
        if name == "long_filter":  # OFF transitions are events too
            for t in c.index[ends]:
                out.append({"alert": "long_filter_off", "start": t, "end": None})
    return sorted(out, key=lambda e: e["start"])
