"""Network fetchers. Each returns plain pandas data and raises on failure; callers decide fallbacks.
Only the standard library is used for HTTP (urllib), so the job needs just pandas + numpy."""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Callable

import pandas as pd

UA = {"User-Agent": "eth-bull-bear-meter/1.0 (+research)"}
BROWSER_UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
              "Accept": "text/html,application/xhtml+xml", "Accept-Language": "en-GB,en;q=0.9"}
KLINES = "https://data-api.binance.vision/api/v3/klines?symbol=ETHUSDT&interval=1h&limit=1000&startTime={}"


def get(url: str, data: dict | None = None, timeout: int = 30):
    body = json.dumps(data).encode() if data is not None else None
    headers = {**UA, **({"Content-Type": "application/json"} if body else {})}
    req = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return raw.decode("utf-8", "replace")


def get_json(url: str, data: dict | None = None):
    return json.loads(get(url, data))


def now_ms() -> int:
    return int(time.time() * 1000)


# ------------------------------------------------------------------ candles
def klines(start: pd.Timestamp) -> pd.DataFrame:
    """Closed ETHUSDT 1h candles from `start` (UTC) to now, paging forward 1000 at a time."""
    rows, cursor = [], int(start.timestamp() * 1000)
    while True:
        batch = get_json(KLINES.format(cursor))
        if not batch:
            break
        rows += batch
        cursor = batch[-1][0] + 3_600_000
        if len(batch) < 1000:
            break
    cutoff = now_ms()
    rows = [r for r in rows if r[6] < cutoff]  # closeTime < now: closed candles only
    df = pd.DataFrame([r[:6] for r in rows], columns=["ts", "open", "high", "low", "close", "volume"])
    df.index = pd.to_datetime(df.pop("ts"), unit="ms")
    return df.astype(float)


# ------------------------------------------------------------------ funding (8h-equivalent rates, fractions)
def funding_binance(start: pd.Timestamp) -> pd.Series:
    out, cursor = [], int(start.timestamp() * 1000)
    while True:
        b = get_json(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol=ETHUSDT&limit=1000&startTime={cursor}")
        if not b:
            break
        out += [(x["fundingTime"], float(x["fundingRate"])) for x in b]
        cursor = b[-1]["fundingTime"] + 1
        if len(b) < 1000:
            break
    return _series(out)


def funding_okx(start: pd.Timestamp) -> pd.Series:
    out, after = [], ""
    for _ in range(40):  # OKX keeps ~3 months; pages of 100, newest first
        d = get_json("https://www.okx.com/api/v5/public/funding-rate-history?instId=ETH-USDT-SWAP&limit=100" + after)["data"]
        if not d:
            break
        out += [(int(x["fundingTime"]), float(x.get("realizedRate") or x["fundingRate"])) for x in d]
        oldest = int(d[-1]["fundingTime"])
        if oldest <= start.timestamp() * 1000:
            break
        after = f"&after={oldest}"
    return _series(out).loc[start:]


def funding_bybit(start: pd.Timestamp) -> pd.Series:
    out, end = [], now_ms()
    for _ in range(60):
        d = get_json(f"https://api.bybit.com/v5/market/funding/history?category=linear&symbol=ETHUSDT&limit=200&endTime={end}")
        lst = d.get("result", {}).get("list", [])
        if not lst:
            break
        out += [(int(x["fundingRateTimestamp"]), float(x["fundingRate"])) for x in lst]
        oldest = min(int(x["fundingRateTimestamp"]) for x in lst)
        if oldest <= start.timestamp() * 1000:
            break
        end = oldest - 1
    return _series(out).loc[start:]


def funding_hyperliquid(start: pd.Timestamp) -> pd.Series:
    """Hyperliquid pays hourly; x8 converts to an 8h-equivalent rate."""
    out, cursor = [], int(start.timestamp() * 1000)
    for _ in range(200):
        b = get_json("https://api.hyperliquid.xyz/info", {"type": "fundingHistory", "coin": "ETH", "startTime": cursor})
        if not b:
            break
        out += [(int(x["time"]), float(x["fundingRate"]) * 8) for x in b]
        cursor = int(b[-1]["time"]) + 1
        if len(b) < 500:
            break
    return _series(out)


ARCHIVE = "https://data.binance.vision/data/futures/um/monthly/fundingRate/ETHUSDT/ETHUSDT-fundingRate-{}.zip"


def funding_binance_archive(start: pd.Timestamp) -> pd.Series:
    """Binance's public data archive: one zip per month (calc_time, funding_interval_hours, last_funding_rate).
    Reachable from regions where the live API is blocked. Months not published yet are skipped."""
    import io, zipfile
    now = pd.Timestamp.now("UTC").tz_localize(None)
    months = pd.period_range(max(start, pd.Timestamp("2019-11-01")).to_period("M"), (now.normalize().replace(day=1) - pd.Timedelta(days=1)).to_period("M"), freq="M")
    out = []
    for mth in months:
        try:
            req = urllib.request.Request(ARCHIVE.format(mth.strftime("%Y-%m")), headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                z = zipfile.ZipFile(io.BytesIO(r.read()))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                continue
            raise
        for line in z.read(z.namelist()[0]).decode().splitlines()[1:]:
            t, interval, rate = line.split(",")[:3]
            out.append((int(t) // 1000 * 1000, float(rate) * 8 / float(interval)))  # 8h-equivalent
    return _series(out).loc[start:]


FUNDING: dict[str, Callable[[pd.Timestamp], pd.Series]] = {
    "binance": funding_binance, "okx": funding_okx, "bybit": funding_bybit, "hyperliquid": funding_hyperliquid}


def _series(pairs) -> pd.Series:
    if not pairs:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    s = pd.Series(dict(pairs)).sort_index()
    s.index = pd.to_datetime(s.index, unit="ms")
    return s[~s.index.duplicated()]


# ------------------------------------------------------------------ Fear & Greed (daily, 0-100)
_FG_LABEL = r"(Extreme Fear|Extreme Greed|Fear|Greed|Neutral)"
_FG_PATTERNS = [  # as served by ethereumfear.com (Dec 2026): <title>, og:title and the page's <h2>
    re.compile(r"Ethereum Fear and Greed Index Today:\s*(\d{1,3})\s*\(" + _FG_LABEL + r"\)", re.I),
    re.compile(r"Ethereum Fear and Greed Index today:\s*(\d{1,3})\s*(?:—|-|&#8212;|&mdash;)\s*" + _FG_LABEL, re.I),
]


def fg_ethereumfear(url: str = "https://ethereumfear.com") -> float:
    """Today's Ethereum Fear & Greed number (0-100) from ethereumfear.com, read from the server-rendered HTML.
    Raises if the page no longer matches, so the caller keeps the last value and marks F1 stale."""
    req = urllib.request.Request(url, headers=BROWSER_UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        html = r.read().decode("utf-8", "replace")
    vals = {int(m.group(1)) for pat in _FG_PATTERNS for m in pat.finditer(html)}
    vals = {v for v in vals if 0 <= v <= 100}
    if len(vals) != 1:
        raise ValueError(f"ethereumfear.com: expected one reading, found {sorted(vals) or 'none'} (layout may have changed)")
    return float(vals.pop())


# ------------------------------------------------------------------ US spot ETH ETF flows (daily, US$m)
FARSIDE_ETH = "https://farside.co.uk/ethereum-etf-flow-all-data/"


def _num(cell: str):
    cell = cell.replace(",", "").strip()
    if cell in ("", "-"):
        return None
    neg = cell.startswith("(") and cell.endswith(")")
    return -float(cell.strip("()")) if neg else float(cell)


def etf_flows_farside(url: str = FARSIDE_ETH) -> pd.Series:
    """Daily TOTAL net flow (US$m) for all US spot ETH ETFs from Farside's all-data table.
    A day whose row still has '-' in any fund column is incomplete and is skipped (it is filled in later)."""
    req = urllib.request.Request(url, headers=BROWSER_UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        html = r.read().decode("utf-8", "replace")
    out, rejected = {}, []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.S | re.I):
        cells = [re.sub(r"<[^>]+>", "", c).replace("&nbsp;", " ").strip()
                 for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, flags=re.S | re.I)]
        if len(cells) < 3 or not re.fullmatch(r"\d{2} \w{3} \d{4}", cells[0]):
            continue
        if any(c.strip() == "-" for c in cells[1:-1]):
            continue
        total = _num(cells[-1])
        if total is None:
            continue
        day = pd.to_datetime(cells[0], format="%d %b %Y")
        funds = [_num(c) for c in cells[1:-1]]
        why = etf_row_problem(total, funds)
        if why:
            rejected.append({"date": str(day.date()), "total_usd_m": total, "problem": why})
            continue
        out[day] = total
    if not out:
        raise ValueError("Farside: flow table not found (page blocked or layout changed)")
    s = pd.Series(out).sort_index()
    s.attrs["rejected"] = rejected
    return s


ETF_MAX_DAY_USD_M = 2000.0  # about twice the largest day since launch ($1,018.8m on 2025-08-11)


def etf_row_problem(total: float, funds: list) -> str | None:
    """Plausibility checks on one Farside row; a failing row is not stored (any earlier value is kept)."""
    if abs(total) > ETF_MAX_DAY_USD_M:
        return f"daily total {total:+,.1f} $m is beyond +-{ETF_MAX_DAY_USD_M:,.0f} $m"
    vals = [f for f in funds if f is not None]
    if vals and abs(sum(vals) - total) > max(1.0, 0.01 * abs(total)):
        return f"total {total:+,.1f} $m does not match the sum of the funds {sum(vals):+,.1f} $m (layout may have changed)"
    return None


def etf_flows_sosovalue(api_key: str) -> pd.Series:
    """Fallback: SoSoValue's free API (key by e-mail request). Returns US$m. Untested here: check field names on first use."""
    req = urllib.request.Request("https://api.sosovalue.xyz/openapi/v2/etf/historicalInflowChart",
                                 data=json.dumps({"type": "us-eth-spot"}).encode(),
                                 headers={**UA, "Content-Type": "application/json", "x-soso-api-key": api_key})
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.load(r)
    rows = d.get("data") or []
    s = pd.Series({pd.to_datetime(x["date"]): float(x["totalNetInflow"]) / 1e6 for x in rows})
    if s.empty:
        raise ValueError("SoSoValue: empty response")
    return s.sort_index()


# ------------------------------------------------------------------ second price source (check only)
def coinbase_close(open_utc: pd.Timestamp) -> float:
    """Close of Coinbase's ETH-USD hourly candle that opened at open_utc. Used only to flag a bad Binance candle."""
    t0 = pd.Timestamp(open_utc)
    url = ("https://api.exchange.coinbase.com/products/ETH-USD/candles?granularity=3600"
           f"&start={t0.strftime('%Y-%m-%dT%H:%M:%SZ')}&end={(t0 + pd.Timedelta(hours=1)).strftime('%Y-%m-%dT%H:%M:%SZ')}")
    rows = get_json(url)  # [time, low, high, open, close, volume], time = candle open (unix seconds)
    for r in rows:
        if pd.Timestamp(int(r[0]), unit="s") == t0:
            return float(r[4])
    raise ValueError(f"Coinbase: no candle for {t0}")
