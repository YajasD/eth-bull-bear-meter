"""ETH bull/bear meter (0 = extremely bearish, 100 = extremely bullish), standalone live version.

Each run fetches the last ~250 days of ETHUSDT 1h candles from Binance's public market-data API
(no account or key needed), drops the candle still forming, computes the meter and appends the
reading to eth_meter_log.csv. Schedule it at minute 1 of every hour to get an hourly meter.

  python eth_meter.py                 # live from Binance
  python eth_meter.py data.csv        # from a CSV with timestamp,open,high,low,close,volume

Needs Python 3.9+ with pandas and numpy. Components and weights are documented in the strategy summary doc.
"""
import csv, json, os, sys, time, urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

URL = "https://data-api.binance.vision/api/v3/klines?symbol=ETHUSDT&interval=1h&limit=1000&endTime={}"


def fetch(days=250):
    end = int(time.time() * 1000); rows = []
    while len(rows) < days * 24:
        with urllib.request.urlopen(URL.format(end), timeout=30) as r:
            batch = json.load(r)
        if not batch: break
        rows = batch + rows; end = batch[0][0] - 1
    now_ms = time.time() * 1000
    rows = [r for r in rows if r[6] < now_ms]  # closed candles only
    df = pd.DataFrame([r[:6] for r in rows], columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df.timestamp, unit="ms")
    df[["open", "high", "low", "close", "volume"]] = df[["open", "high", "low", "close", "volume"]].astype(float)
    return df.drop_duplicates("timestamp").set_index("timestamp").sort_index().asfreq("1h").ffill()


def load(path):
    df = pd.read_csv(path, parse_dates=["timestamp"]).drop_duplicates("timestamp")
    return df.sort_values("timestamp").set_index("timestamp").asfreq("1h").ffill()


def h4(df):
    return df.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()


def ich_lines(b, t, k, s):
    mid = lambda n: (b.high.rolling(n).max() + b.low.rolling(n).min()) / 2
    ten, kij, sb = mid(t), mid(k), mid(s)
    sa = (ten + kij) / 2
    return pd.DataFrame({"close": b.close, "ten": ten, "kij": kij, "cloud_a": sa.shift(k), "cloud_b": sb.shift(k)})


D = 24
WEIGHTS = {"A": 25, "B": 25, "C": 25, "D": 10, "E": 15}
PILLAR = {"A1": "A", "A2": "A", "A3": "A", "A4": "A", "B1": "B", "B2": "B", "B3": "B", "B4": "B", "B5": "B",
          "C1": "C", "C2": "C", "C3": "C", "D1": "D", "D2": "D", "E": "E"}
NAMES = {"A1": "Close vs 200-day SMA", "A2": "50-day SMA slope", "A3": "Close vs 20-week SMA",
         "A4": "Daily Ichimoku cloud", "B1": "28-day return", "B2": "84-day return", "B3": "20 vs 50-day EMA",
         "B4": "Close vs 30-day VWAP", "B5": "Close vs 21-day EMA", "C1": "4h Ichimoku (TK + cloud)",
         "C2": "4h EMA 12 vs 21", "C3": "7-day return", "D1": "Volume confirms move", "D2": "20-day high/low structure",
         "E": "Early-reversal score (deep lows only)"}


def from_4h(s4, idx):
    # a 4h candle starting at s closes at s+4h; an hourly candle starting at t closes at t+1h
    return s4.set_axis(s4.index + pd.Timedelta(hours=3)).reindex(idx, method="ffill")


def components(h):
    c, hi, lo, v = h.close, h.high, h.low, h.volume
    sg = np.sign
    sma = lambda n: c.rolling(n * D).mean()
    ema = lambda n: c.ewm(span=n * D, adjust=False).mean()
    ret = lambda n: c / c.shift(n * D) - 1
    mid = lambda n: (hi.rolling(n * D).max() + lo.rolling(n * D).min()) / 2
    sma50 = sma(50)
    ten, kij = mid(9), mid(26)
    ca, cb = ((ten + kij) / 2).shift(26 * D), mid(52).shift(26 * D)
    top, bot = np.maximum(ca, cb), np.minimum(ca, cb)
    typical = (hi + lo + c) / 3
    vwap = (typical * v).rolling(30 * D).sum() / v.rolling(30 * D).sum()
    r7 = ret(7)
    # 4h
    b4 = h4(h); L = ich_lines(b4, 9, 26, 52)
    t4, b4c = L[["cloud_a", "cloud_b"]].max(axis=1), L[["cloud_a", "cloud_b"]].min(axis=1)
    c1 = 0.5 * sg(L.ten - L.kij) + 0.5 * pd.Series(np.where(L.close > t4, 1, np.where(L.close < b4c, -1, 0)), L.index)
    e12, e21 = b4.close.ewm(span=12, adjust=False).mean(), b4.close.ewm(span=21, adjust=False).mean()
    # reversal
    dd90 = c / hi.rolling(90 * D).max() - 1
    delta = c.diff(D)  # daily-length changes for an RSI on a rolling daily basis
    gain = delta.clip(lower=0).rolling(14 * D).mean(); loss = (-delta.clip(upper=0)).rolling(14 * D).mean()
    rsi = 100 - 100 / (1 + gain / loss)
    capit = (ret(1) < -0.08) & (v.rolling(D).sum() > 2 * v.rolling(30 * D).sum() / 30)
    low30 = lo.rolling(30 * D).min()
    e20 = ema(20); below = (c < e20).astype(int)
    below_run = below.groupby((below == 0).cumsum()).cumsum()
    reclaim = (c > e20) & (below_run.shift(1) >= 20 * D)
    m28 = ret(28)
    w = lambda s, n: s.rolling(n * D).max().astype(bool)
    E = (w(capit | (rsi < 30), 30).astype(int) + (~w(lo <= low30, 10)).astype(int) + w(reclaim, 5).astype(int)
         + w((m28 > 0) & (m28.shift(1) <= 0), 5).astype(int) + (c > hi.rolling(20 * D).max().shift(1)).astype(int)
         + ((v.rolling(7 * D).mean() > v.rolling(30 * D).mean()) & (r7 > 0)).astype(int))
    return pd.DataFrame({
        "A1": sg(c - sma(200)), "A2": sg(sma50 - sma50.shift(10 * D)), "A3": sg(c - sma(140)),
        "A4": np.where(c > top, 1, np.where(c < bot, -1, 0)),
        "B1": np.tanh(m28 / 0.15), "B2": np.tanh(ret(84) / 0.30), "B3": sg(ema(20) - ema(50)),
        "B4": sg(c - vwap), "B5": sg(c - ema(21)),
        "C1": from_4h(c1, h.index), "C2": from_4h(sg(e12 - e21), h.index), "C3": np.tanh(r7 / 0.08),
        "D1": np.where(v.rolling(7 * D).mean() > v.rolling(30 * D).mean(), sg(r7), 0),
        "D2": w(hi >= hi.rolling(20 * D).max(), 5).astype(int) - w(lo <= lo.rolling(20 * D).min(), 5).astype(int),
        "E": np.where(dd90 < -0.25, E / 6, 0.0),
    }, index=h.index).iloc[200 * D:]


def meter(comp):
    pill = {p: comp[[k for k in comp if PILLAR[k] == p]].mean(axis=1) for p in WEIGHTS}
    tot = sum(WEIGHTS[p] * pill[p] for p in WEIGHTS) / sum(WEIGHTS.values())
    return (50 + 50 * tot).rename("meter"), pd.DataFrame(pill)


def label(m):
    return ("Extremely bearish" if m < 20 else "Bearish" if m < 40 else "Neutral" if m <= 60
            else "Bullish" if m <= 80 else "Extremely bullish")




def now(h, comp, m, pill):
    t = m.index[-1] + pd.Timedelta(hours=1)
    names = {"A": "Long-term trend", "B": "Medium-term trend", "C": "Short-term trend (4h)", "D": "Participation", "E": "Reversal from lows"}
    print(f"ETH bull/bear meter, {t:%Y-%m-%d %H:%M} UTC, ETH ${h.close.iloc[-1]:,.2f}")
    print(f"  {m.iloc[-1]:.0f}/100  {label(m.iloc[-1])}   (24h ago {m.iloc[-25]:.0f}, 7d ago {m.iloc[-169]:.0f}, 30d ago {m.iloc[-721]:.0f})")
    for p in WEIGHTS:
        print(f"  {names[p]:<24} weight {WEIGHTS[p]:>2}  score {pill[p].iloc[-1]:+.2f}")
        for k in comp:
            if PILLAR[k] == p:
                print(f"      {NAMES[k]:<38} {comp[k].iloc[-1]:+.2f}")
    log = "eth_meter_log.csv"; new = not os.path.exists(log)
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["time_utc", "eth_close", "meter", "label"] + list(WEIGHTS))
        w.writerow([f"{t:%Y-%m-%d %H:%M}", round(h.close.iloc[-1], 2), round(m.iloc[-1], 1), label(m.iloc[-1])]
                   + [round(pill[p].iloc[-1], 3) for p in WEIGHTS])


if __name__ == "__main__":
    h = load(sys.argv[1]) if len(sys.argv) > 1 else fetch()
    comp = components(h); m, pill = meter(comp)
    now(h, comp, m, pill)
