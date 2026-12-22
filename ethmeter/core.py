"""Pure meter logic: hourly candles -> raw features -> input scores -> part scores -> meter.

No I/O here. Every function takes data and returns new data. Parts A-E are a line-for-line
port of eth_meter.py (the source of truth); tests/test_parity.py checks they match exactly.
Index convention (as in eth_meter.py): a row is labelled by its candle's OPEN time, so the
reading for row t is available at t + 1h.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

D = 24
WARMUP = 200 * D

PARTS = {"A": "Long-term trend", "B": "Medium-term trend", "C": "Short-term trend (4h)",
         "D": "Participation", "E": "Reversal from lows", "F": "Sentiment & positioning", "G": "ETF flows"}
WEIGHTS = {"v1": {"A": 25, "B": 25, "C": 25, "D": 10, "E": 15},
           "v2": {"A": 25, "B": 25, "C": 25, "D": 10, "E": 15, "F": 10, "G": 10}}  # v1's weights kept; F and G added on top
INPUTS = {  # id -> (part, name)
    "A1": ("A", "Close vs 200-day SMA"), "A2": ("A", "50-day SMA slope"),
    "A3": ("A", "Close vs 20-week SMA"), "A4": ("A", "Daily Ichimoku cloud"),
    "B1": ("B", "28-day return"), "B2": ("B", "84-day return"), "B3": ("B", "20 vs 50-day EMA"),
    "B4": ("B", "Close vs 30-day VWAP"), "B5": ("B", "Close vs 21-day EMA"),
    "C1": ("C", "4h Ichimoku (TK + cloud)"), "C2": ("C", "4h EMA 12 vs 21"), "C3": ("C", "7-day return"),
    "D1": ("D", "Volume confirms move"), "D2": ("D", "20-day high/low structure"),
    "E": ("E", "Early-reversal score (deep lows only)"),
    "F1": ("F", "Ethereum Fear & Greed (contrarian)"), "F2": ("F", "Funding rate (shown, not scored)"),
    "G1": ("G", "ETF flow streak"), "G2": ("G", "ETF net flow, last 5 days"),
}
E_SIGNS = {"E1": "Exhaustion (RSI < 30 or capitulation, 30d)", "E2": "Low holding (no new 30d low in 10d)",
           "E3": "Reclaimed 20-day EMA after 20d below", "E4": "28-day momentum turned up",
           "E5": "Broke above 20-day high", "E6": "Volume with up move"}
BANDS = [(0, 20, "Extremely bearish"), (20, 40, "Bearish"), (40, 60, "Neutral"),
         (60, 80, "Bullish"), (80, 100, "Extremely bullish")]


def label(m: float) -> str:
    """Same boundaries as eth_meter.label."""
    if m is None or not np.isfinite(m):
        return "n/a"
    return ("Extremely bearish" if m < 20 else "Bearish" if m < 40 else "Neutral" if m <= 60
            else "Bullish" if m <= 80 else "Extremely bullish")


# ---------------------------------------------------------------- candles helpers
def regularize(df: pd.DataFrame) -> pd.DataFrame:
    """Sort, dedupe and forward-fill missing hours (as the research did)."""
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df[["open", "high", "low", "close", "volume"]].astype(float).asfreq("1h").ffill()


def h4(df: pd.DataFrame) -> pd.DataFrame:
    return df.resample("4h").agg({"open": "first", "high": "max", "low": "min",
                                  "close": "last", "volume": "sum"}).dropna()


def ich_lines(b: pd.DataFrame, t: int, k: int, s: int) -> pd.DataFrame:
    mid = lambda n: (b.high.rolling(n).max() + b.low.rolling(n).min()) / 2
    ten, kij, sb = mid(t), mid(k), mid(s)
    sa = (ten + kij) / 2
    return pd.DataFrame({"close": b.close, "ten": ten, "kij": kij, "cloud_a": sa.shift(k), "cloud_b": sb.shift(k)})


def from_4h(s4: pd.Series, idx: pd.DatetimeIndex) -> pd.Series:
    """A 4h candle starting at s closes at s+4h; the hourly row t closes at t+1h -> shift +3h, ffill."""
    return s4.set_axis(s4.index + pd.Timedelta(hours=3)).reindex(idx, method="ffill")


# ---------------------------------------------------------------- features (raw values)
def features(h: pd.DataFrame) -> pd.DataFrame:
    """All raw intermediate series used by the scores, on the full hourly index (no warm-up cut)."""
    c, hi, lo, v = h.close, h.high, h.low, h.volume
    sg = np.sign
    sma = lambda n: c.rolling(n * D).mean()
    ema = lambda n: c.ewm(span=n * D, adjust=False).mean()
    ret = lambda n: c / c.shift(n * D) - 1
    mid = lambda n: (hi.rolling(n * D).max() + lo.rolling(n * D).min()) / 2
    w = lambda s, n: s.rolling(n * D).max().astype(bool)

    sma50 = sma(50)
    ten, kij = mid(9), mid(26)
    ca, cb = ((ten + kij) / 2).shift(26 * D), mid(52).shift(26 * D)
    top, bot = np.maximum(ca, cb), np.minimum(ca, cb)
    typical = (hi + lo + c) / 3
    vwap = (typical * v).rolling(30 * D).sum() / v.rolling(30 * D).sum()
    r7 = ret(7)
    vol7, vol30 = v.rolling(7 * D).mean(), v.rolling(30 * D).mean()

    # 4h chart
    b4 = h4(h)
    L = ich_lines(b4, 9, 26, 52)
    t4, b4c = L[["cloud_a", "cloud_b"]].max(axis=1), L[["cloud_a", "cloud_b"]].min(axis=1)
    tk4 = sg(L.ten - L.kij)
    cloud4 = pd.Series(np.where(L.close > t4, 1, np.where(L.close < b4c, -1, 0)), L.index)
    c1 = 0.5 * tk4 + 0.5 * cloud4
    e12, e21 = b4.close.ewm(span=12, adjust=False).mean(), b4.close.ewm(span=21, adjust=False).mean()
    tk_cross4 = tk4.diff().fillna(0)  # +2 bullish cross, -2 bearish cross (on the 4h bar that closes)

    # reversal (E)
    hi90 = hi.rolling(90 * D).max()
    dd90 = c / hi90 - 1
    delta = c.diff(D)
    gain = delta.clip(lower=0).rolling(14 * D).mean()
    loss = (-delta.clip(upper=0)).rolling(14 * D).mean()
    rsi = 100 - 100 / (1 + gain / loss)
    capit = (ret(1) < -0.08) & (v.rolling(D).sum() > 2 * v.rolling(30 * D).sum() / 30)
    low30 = lo.rolling(30 * D).min()
    e20 = ema(20)
    below = (c < e20).astype(int)
    below_run = below.groupby((below == 0).cumsum()).cumsum()
    reclaim = (c > e20) & (below_run.shift(1) >= 20 * D)
    m28 = ret(28)
    hi20_prev = hi.rolling(20 * D).max().shift(1)
    e_signs = {
        "E1": w(capit | (rsi < 30), 30).astype(int),
        "E2": (~w(lo <= low30, 10)).astype(int),
        "E3": w(reclaim, 5).astype(int),
        "E4": w((m28 > 0) & (m28.shift(1) <= 0), 5).astype(int),
        "E5": (c > hi20_prev).astype(int),
        "E6": ((vol7 > vol30) & (r7 > 0)).astype(int),
    }
    return pd.DataFrame({
        "close": c, "sma200": sma(200), "sma50": sma50, "sma50_prev": sma50.shift(10 * D), "sma140": sma(140),
        "cloud_top": top, "cloud_bot": bot,
        "m28": m28, "r84": ret(84), "ema20": e20, "ema50": ema(50), "vwap": vwap, "ema21": ema(21),
        "c1": from_4h(c1, h.index), "tk4": from_4h(tk4, h.index), "cloud4": from_4h(cloud4, h.index),
        "tk_cross4": from_4h(tk_cross4, h.index).where(lambda s: h.index.hour % 4 == 3, 0.0),
        "close4": from_4h(b4.close, h.index), "ten4": from_4h(L.ten, h.index), "kij4": from_4h(L.kij, h.index),
        "cloud4_top": from_4h(t4, h.index), "cloud4_bot": from_4h(b4c, h.index),
        "hi20": hi.rolling(20 * D).max(), "lo20": lo.rolling(20 * D).min(),
        "e12_4h": from_4h(e12, h.index), "e21_4h": from_4h(e21, h.index),
        "r7": r7, "vol7": vol7, "vol30": vol30,
        "hi20_hit": w(hi >= hi.rolling(20 * D).max(), 5).astype(int),
        "lo20_hit": w(lo <= lo.rolling(20 * D).min(), 5).astype(int),
        "hi90": hi90, "dd90": dd90, "rsi": rsi, "capit": capit.astype(int),
        "capit24": w(capit, 1).astype(int), "hi20_prev": hi20_prev, "low30": low30,
        **e_signs,
    }, index=h.index)


# ---------------------------------------------------------------- scores A-E
def price_scores(f: pd.DataFrame) -> pd.DataFrame:
    """Input scores A1..E from features. Expressions mirror eth_meter.components exactly."""
    sg, c = np.sign, f.close
    e_raw = f[list(E_SIGNS)].sum(axis=1)
    return pd.DataFrame({
        "A1": sg(c - f.sma200), "A2": sg(f.sma50 - f.sma50_prev), "A3": sg(c - f.sma140),
        "A4": np.where(c > f.cloud_top, 1, np.where(c < f.cloud_bot, -1, 0)),
        "B1": np.tanh(f.m28 / 0.15), "B2": np.tanh(f.r84 / 0.30), "B3": sg(f.ema20 - f.ema50),
        "B4": sg(c - f.vwap), "B5": sg(c - f.ema21),
        "C1": f.c1, "C2": sg(f.e12_4h - f.e21_4h), "C3": np.tanh(f.r7 / 0.08),
        "D1": np.where(f.vol7 > f.vol30, sg(f.r7), 0),
        "D2": f.hi20_hit - f.lo20_hit,
        "E": np.where(f.dd90 < -0.25, e_raw / 6, 0.0),
    }, index=f.index)


# ---------------------------------------------------------------- part F (sentiment)
def asof(series: pd.Series, idx: pd.DatetimeIndex, available_at: pd.Timedelta) -> pd.Series:
    """Value known at each hourly row's reading time (row t is read at t+1h).
    `available_at` is the delay between a series timestamp and when it may be used."""
    if series is None or series.empty:
        return pd.Series(np.nan, idx)
    s = series.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s.index = s.index + available_at
    return pd.Series(s.reindex(idx + pd.Timedelta(hours=1), method="ffill").to_numpy(), idx)


def fg_daily_scores(fg: pd.Series) -> pd.DataFrame:
    """F1 on the daily F&G series (index = publication date, 00:00 UTC)."""
    if fg is None or fg.dropna().empty:
        return pd.DataFrame(columns=["fg", "fresh", "F1"], dtype=float)
    fg = fg.dropna().sort_index().asfreq("1D").ffill()
    first_spike = (fg >= 70) & (fg.shift(1).rolling(10).max() < 70)  # first day >= 70 after 10+ days below
    fresh = first_spike.rolling(7, min_periods=1).max().astype(bool)
    f1 = np.where(fresh, -1.0, np.where(fg >= 75, -0.5, np.where(fg <= 20, 0.5, 0.0)))
    return pd.DataFrame({"fg": fg, "fresh": fresh.astype(int), "F1": f1}, index=fg.index)


def funding_frame(rates: pd.Series) -> pd.DataFrame:
    """Funding settlements (8h rates, as fractions). f24 = mean of the last 24h of rates;
    p = percentile of f24 among the previous 365 days (needs 180 days of history, else NaN)."""
    if rates is None or rates.dropna().empty:
        return pd.DataFrame(columns=["f24", "pct", "crowded_long"], dtype=float)
    r = rates.dropna().sort_index()
    f24 = r.rolling("24h").mean()
    span = f24.index.to_series().diff().dt.total_seconds().median() or 8 * 3600
    need = int(180 * 86400 / span)
    pct = f24.rolling("365D").apply(lambda x: (x <= x[-1]).mean() * 100, raw=True)
    count = f24.rolling("365D").count()
    pct = pct.where(count >= need)
    minus1 = (pct >= 95) | (f24 >= 0.0005)
    return pd.DataFrame({"f24": f24, "pct": pct,
                         "crowded_long": (minus1.rolling(3).sum() >= 3).astype(int)}, index=r.index)


def f2_score(f24: pd.Series, pct: pd.Series, r7: pd.Series) -> pd.Series:
    """F2 rules, most extreme first. Fixed thresholds always apply; percentiles once history exists."""
    p = pct.fillna(50.0)
    return pd.Series(np.select(
        [(p <= 5) | (f24 <= -0.0002), (p >= 95) | (f24 >= 0.0005), (p >= 85) | (f24 >= 0.0003),
         (f24 <= 0) & (r7 < 0)],
        [1.0, -1.0, -0.5, 0.5], default=0.0), f24.index).where(f24.notna())


# ---------------------------------------------------------------- part G (US spot ETH ETF flows)
ETF_SMALL = 4_000.0        # ETH: smaller days neither extend nor break a streak (~$10m at $2,500)
ETF_FULL = (3, 60_000.0)   # 3+ days and 60k+ ETH in the same direction -> +-1 (~$150m at $2,500)
ETF_HALF = (2, 40_000.0)   # 2+ days and 40k+ ETH -> +-0.5 (~$100m)
ETF_SCALE5 = 120_000.0     # G2 = tanh(5-day net flow in ETH / 120k ETH) (~$300m)
ETF_DELAY = pd.Timedelta(days=1, hours=8)    # day d's total is used from d+1 08:00 UTC = 13:30 IST, once Farside's row is complete


def etf_daily_scores(flows: pd.Series | None, price: pd.Series | None = None) -> pd.DataFrame:
    """flows: daily total net flow in US$m by US trading date. Scored in ETH (US$ / that day's ETH close),
    so the thresholds mean the same amount of ETH at $1,500 or $4,500. Without prices, $2,500 is assumed."""
    cols = ["flow", "flow_eth", "streak", "cum", "cum_eth", "sum5", "sum5_eth", "G1", "G2"]
    if flows is None or flows.dropna().empty:
        return pd.DataFrame(columns=cols, dtype=float)
    f = flows.dropna().sort_index()
    if price is not None and len(price):
        px = price.resample("1D").last().reindex(f.index, method="ffill").bfill()
    else:
        px = pd.Series(2500.0, f.index)
    fe = f * 1e6 / px
    sign, n, cum, cume, rows = 0, 0, 0.0, 0.0, []
    for x, xe in zip(f.to_numpy(), fe.to_numpy()):
        sx = 0 if abs(xe) < ETF_SMALL else (1 if xe > 0 else -1)
        if sx:
            if sx == sign: n += 1; cum += x; cume += xe
            else: sign, n, cum, cume = sx, 1, x, xe
        rows.append((sign * n, cum if sign else 0.0, cume if sign else 0.0))
    st = pd.DataFrame(rows, columns=["streak", "cum", "cum_eth"], index=f.index)
    s, c = st.streak, st.cum_eth
    g1 = np.select([(s <= -ETF_FULL[0]) & (c <= -ETF_FULL[1]), (s >= ETF_FULL[0]) & (c >= ETF_FULL[1]),
                    (s <= -ETF_HALF[0]) & (c <= -ETF_HALF[1]), (s >= ETF_HALF[0]) & (c >= ETF_HALF[1])],
                   [-1.0, 1.0, -0.5, 0.5], 0.0)
    sum5, sum5e = f.rolling(5, min_periods=1).sum(), fe.rolling(5, min_periods=1).sum()
    return pd.DataFrame({"flow": f, "flow_eth": fe, "streak": s, "cum": st.cum, "cum_eth": c, "sum5": sum5,
                         "sum5_eth": sum5e, "G1": g1, "G2": np.tanh(sum5e / ETF_SCALE5)}, index=f.index)


def etf_scores(idx: pd.DatetimeIndex, flows: pd.Series | None, price: pd.Series | None = None) -> pd.DataFrame:
    d = etf_daily_scores(flows, price)
    out = pd.DataFrame({f"etf_{k}" if k not in ("G1", "G2") else k: asof(d.get(k), idx, ETF_DELAY)
                        for k in ["flow", "flow_eth", "streak", "cum", "cum_eth", "sum5", "sum5_eth", "G1", "G2"]}, index=idx)
    if len(d):  # stale after 5 days without a new trading day (covers long weekends and holidays)
        last = asof(pd.Series(d.index, d.index), idx, ETF_DELAY)
        out["etf_date"] = last
        old = ((idx + pd.Timedelta(hours=1)) - pd.to_datetime(last)) > pd.Timedelta(days=5)
        out.loc[old, ["G1", "G2"]] = np.nan
    return out


def fg_obs_scores(obs: pd.Series | None) -> pd.DataFrame:
    """F1 at each Fear & Greed observation (index = time we read it). The reading is used from that moment.
    Day rules (fresh spike = first day >= 70 after 10+ days below, held 7 days) use the last reading of each
    earlier day plus the current reading as today's."""
    cols = ["fg", "fresh", "F1", "fg_time"]
    if obs is None or obs.dropna().empty:
        return pd.DataFrame(columns=cols, dtype=float)
    obs = obs.dropna().sort_index()
    obs = obs[~obs.index.duplicated(keep="last")]
    daily = obs.groupby(obs.index.normalize()).last()
    rows = []
    for t, v in obs.items():
        hist = pd.concat([daily[daily.index < t.normalize()], pd.Series({t.normalize(): v})])
        last = fg_daily_scores(hist).iloc[-1]
        rows.append((float(v), float(last.fresh), float(last.F1), t))
    return pd.DataFrame(rows, columns=cols, index=obs.index)


FG_STALE = pd.Timedelta(days=2)  # readings are taken every 6 hours; older than 2 days -> F1 not scored


def sentiment_scores(idx: pd.DatetimeIndex, fg: pd.Series | None, funding: pd.Series | None,
                     r7: pd.Series) -> pd.DataFrame:
    """F1, F2 plus raw values, aligned to hourly rows with no lookahead."""
    fgo = fg_obs_scores(fg)
    fun = funding_frame(funding)
    f24 = asof(fun.get("f24"), idx, pd.Timedelta(0))
    pct = asof(fun.get("pct"), idx, pd.Timedelta(0))
    out = pd.DataFrame({
        "fg": asof(fgo.get("fg"), idx, pd.Timedelta(0)), "fg_fresh": asof(fgo.get("fresh"), idx, pd.Timedelta(0)),
        "F1": asof(fgo.get("F1"), idx, pd.Timedelta(0)), "fg_time": asof(fgo.get("fg_time"), idx, pd.Timedelta(0)),
        "f24": f24, "f24_pct": pct, "F2": f2_score(f24, pct, r7),
        "crowded_long": asof(fun.get("crowded_long"), idx, pd.Timedelta(0)),
    }, index=idx)
    read = idx + pd.Timedelta(hours=1)
    if len(fgo):
        old = (read - pd.to_datetime(out["fg_time"])) > FG_STALE
        out.loc[old.fillna(True).to_numpy(), "F1"] = np.nan
    if len(fun):
        fu_age = asof(pd.Series(fun.index, fun.index), idx, pd.Timedelta(0))
        out.loc[(read - pd.to_datetime(fu_age)) > pd.Timedelta(days=1), ["F2"]] = np.nan
    return out


# ---------------------------------------------------------------- meter
# Scoring-rule versions. Each master row records the one it was computed under (column rule_version).
# Add a new entry and bump RULE_VERSION whenever a scoring rule changes.
RULE_VERSIONS = {  # id -> when it went live and what changed (published as data/rules_changelog.json)
    "2026-12-17": {"deployed_utc": "2026-12-17T04:59Z", "first_live_row": "2026-12-18 04:00",
                   "change": "Launch rules: F2 funding scored in part F; Fear & Greed used from the day after publication."},
    "2026-12-18a": {"deployed_utc": "2026-12-18T05:15Z", "first_live_row": "2026-12-18 05:00",
                    "change": "F2 funding shown but not scored (a 2020-26 test found the contrarian rule pointed the wrong way)."},
    "2026-12-18b": {"deployed_utc": "2026-12-18T06:22Z", "first_live_row": "2026-12-18 06:00",
                    "change": "Fear & Greed read every 6 hours and used from the moment it is read (was: next day)."},
    "2026-12-22": {"deployed_utc": "2026-12-22T07:02Z", "first_live_row": "2026-12-22 08:00",
                   "change": "v2 part E counts only with 2+ reversal signs, scored (signs - 1) / 5 (was: signs / 6 whenever 25%+ below the 90-day high)."},
}
RULE_VERSION = "2026-12-22"
MODEL_VERSION = "2026-12-22 v2: part E needs 2+ signs, scored (signs-1)/5"  # change this whenever scoring rules change
DISPLAY_ONLY = {"F2"}  # computed and shown, but not averaged into its part. Funding was tested on Binance's
                       # 2020-26 history: contrarian scoring pointed the wrong way (crowded longs were followed by
                       # +10.8% over 30 days) and added nothing beyond the price parts (partial corr -0.017).


# v2 part E (from 2026-12-22): counts only in a deep drawdown with at least 2 of the 6 reversal signs, scored
# (signs - 1) / 5. One sign alone (almost always the 30-day exhaustion flag) was followed by +0.3% over 30 days
# on average, yet switched E's weight on and lifted a falling meter at 98 of 181 drawdown crossings.
# 2+ signs were followed by +10% or more. v1 keeps the spec's rule (signs / 6, always weighted).
E_V2_MIN_SIGNS = 2


def e_v2(f: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """v2's part E score and whether it counts this hour."""
    n = f[list(E_SIGNS)].sum(axis=1)
    on = (f.dd90 < -0.25) & (n >= E_V2_MIN_SIGNS)
    return ((n - 1) / 5).where(on), on.astype(float)


def parts(scores: pd.DataFrame, version: str) -> pd.DataFrame:
    pt = pd.DataFrame({p: scores[[k for k, (pp, _) in INPUTS.items()
                                  if pp == p and k in scores and k not in DISPLAY_ONLY]].mean(axis=1)
                       for p in WEIGHTS[version]}, index=scores.index)
    if version == "v2" and "E_v2" in scores:
        pt["E"] = scores["E_v2"]
    return pt


DYNAMIC_E = {"v1": False, "v2": True}  # v2: part E only carries weight in a deep drawdown with 2+ reversal signs


def effective_weights(scores: pd.DataFrame, version: str) -> pd.DataFrame:
    """Per-hour weights: 0 for a part with no data; in v2 also 0 for E unless 25%+ below the 90-day high with 2+ signs."""
    pt = parts(scores, version)
    W = pt.notna().astype(float).mul(pd.Series(WEIGHTS[version]))
    if DYNAMIC_E[version] and "E_active" in scores:
        W.loc[~scores["E_active"].astype(bool), "E"] = 0.0
    return W


def meter(scores: pd.DataFrame, version: str = "v1") -> tuple[pd.Series, pd.DataFrame]:
    """meter = 50 + 50 * sum(w * part) / sum(w), over parts that count this hour (missing data, inactive E in v2)."""
    pt = parts(scores, version)
    W = effective_weights(scores, version)
    num = (pt.fillna(0) * W).sum(axis=1)
    den = W.sum(axis=1)
    return (50 + 50 * num / den.replace(0, np.nan)).rename(f"meter_{version}"), pt


def compute(h: pd.DataFrame, fg: pd.Series | None = None, funding: pd.Series | None = None,
            etf: pd.Series | None = None) -> dict:
    """Everything for every hour after warm-up: features, scores, parts and both meters."""
    f = features(h)
    sc = pd.concat([price_scores(f), sentiment_scores(f.index, fg, funding, f.r7), etf_scores(f.index, etf, h.close)], axis=1)
    sc["E_v2"], sc["E_active"] = e_v2(f)
    sl = slice(WARMUP, None)
    f, sc = f.iloc[sl], sc.iloc[sl]
    m1, p1 = meter(sc, "v1")
    m2, p2 = meter(sc, "v2")
    return {"features": f, "scores": sc, "m1": m1, "m2": m2, "p1": p1, "p2": p2}
