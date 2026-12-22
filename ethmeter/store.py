"""SQLite storage. Thin functions: connection in, DataFrame/Series out."""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from .core import INPUTS, PARTS

SCHEMA = """
CREATE TABLE IF NOT EXISTS candles_1h (ts INTEGER PRIMARY KEY, open REAL, high REAL, low REAL, close REAL, volume REAL);
CREATE TABLE IF NOT EXISTS fear_greed_daily (source TEXT, date TEXT, value REAL, PRIMARY KEY (source, date));
CREATE TABLE IF NOT EXISTS funding (exchange TEXT, time INTEGER, rate REAL, PRIMARY KEY (exchange, time));
CREATE TABLE IF NOT EXISTS etf_flows (source TEXT, date TEXT, flow_musd REAL, PRIMARY KEY (source, date));
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS fear_greed_obs (source TEXT, ts INTEGER, value REAL, PRIMARY KEY (source, ts));
CREATE TABLE IF NOT EXISTS source_status (source TEXT PRIMARY KEY, last_ok TEXT, last_try TEXT, failures INTEGER, last_error TEXT);
"""
METER_COLS = (["close", "meter_v1", "meter_v2"] + [f"v1_{p}" for p in "ABCDE"] + [f"v2_{p}" for p in PARTS]
              + list(INPUTS))


def connect(path: str) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    cols = ", ".join(f'"{c}" REAL' for c in METER_COLS)
    con.execute(f"CREATE TABLE IF NOT EXISTS meter_hourly (ts INTEGER PRIMARY KEY, {cols})")
    have = {r[1] for r in con.execute("PRAGMA table_info(meter_hourly)")}
    for c in METER_COLS:  # databases made before a new part was added get the new columns
        if c not in have:
            con.execute(f'ALTER TABLE meter_hourly ADD COLUMN "{c}" REAL')
    con.commit()
    return con


def _epoch(idx: pd.DatetimeIndex) -> np.ndarray:
    if len(idx) == 0:
        return np.array([], dtype="int64")
    idx = pd.DatetimeIndex(idx)
    return (idx.as_unit("s").asi8 if hasattr(idx, "as_unit") else idx.asi8 // 10**9).astype("int64")


def _clean(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)


# candles ------------------------------------------------------------
def upsert_candles(con, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    rows = list(zip(_epoch(df.index).tolist(), *(df[c].astype(float).tolist() for c in ["open", "high", "low", "close", "volume"])))
    con.executemany("INSERT OR REPLACE INTO candles_1h VALUES (?,?,?,?,?,?)", rows)
    con.commit()
    return len(rows)


def candles(con) -> pd.DataFrame:
    df = pd.read_sql("SELECT * FROM candles_1h ORDER BY ts", con)
    df.index = pd.to_datetime(df.pop("ts"), unit="s")
    return df


def last_candle(con) -> pd.Timestamp | None:
    (t,) = con.execute("SELECT MAX(ts) FROM candles_1h").fetchone()
    return None if t is None else pd.to_datetime(t, unit="s")


# fear & greed -------------------------------------------------------
def upsert_fg(con, source: str, s: pd.Series) -> int:
    if s is None or len(s) == 0:
        return 0
    rows = [(source, d.strftime("%Y-%m-%d"), float(v)) for d, v in s.dropna().items()]
    con.executemany("INSERT OR REPLACE INTO fear_greed_daily VALUES (?,?,?)", rows)
    con.commit()
    return len(rows)


def fg(con, source: str) -> pd.Series:
    df = pd.read_sql("SELECT date, value FROM fear_greed_daily WHERE source=? ORDER BY date", con, params=(source,))
    return pd.Series(df.value.to_numpy(), pd.to_datetime(df.date), dtype=float)


# ETF flows ----------------------------------------------------------
def upsert_etf(con, source: str, s: pd.Series) -> int:
    if s is None or len(s) == 0:
        return 0
    rows = [(source, d.strftime("%Y-%m-%d"), float(v)) for d, v in s.dropna().items()]
    con.executemany("INSERT OR REPLACE INTO etf_flows VALUES (?,?,?)", rows)
    con.commit()
    return len(rows)


def etf(con, source: str) -> pd.Series:
    df = pd.read_sql("SELECT date, flow_musd FROM etf_flows WHERE source=? ORDER BY date", con, params=(source,))
    return pd.Series(df.flow_musd.to_numpy(), pd.to_datetime(df.date), dtype=float)


# funding ------------------------------------------------------------
def upsert_funding(con, exchange: str, s: pd.Series) -> int:
    if s is None or len(s) == 0:
        return 0
    rows = [(exchange, int(t), float(v)) for t, v in zip(_epoch(s.index).tolist(), s.tolist())]
    con.executemany("INSERT OR REPLACE INTO funding VALUES (?,?,?)", rows)
    con.commit()
    return len(rows)


def funding(con, exchange: str) -> pd.Series:
    df = pd.read_sql("SELECT time, rate FROM funding WHERE exchange=? ORDER BY time", con, params=(exchange,))
    return pd.Series(df.rate.to_numpy(), pd.to_datetime(df.time, unit="s"), dtype=float)


# meter history (append-only: a reading is never rewritten) -----------
def append_meter(con, df: pd.DataFrame) -> int:
    (last,) = con.execute("SELECT MAX(ts) FROM meter_hourly").fetchone()
    if last is not None:
        df = df[_epoch(df.index) > last]
    if df.empty:
        return 0
    cols = ", ".join(f'"{c}"' for c in METER_COLS)
    q = f"INSERT OR IGNORE INTO meter_hourly (ts, {cols}) VALUES ({', '.join('?' * (len(METER_COLS) + 1))})"
    vals = df.reindex(columns=METER_COLS).to_numpy(dtype=float)
    con.executemany(q, [(int(t), *map(_clean, row)) for t, row in zip(_epoch(df.index).tolist(), vals.tolist())])
    con.commit()
    return len(df)


def meter_history(con) -> pd.DataFrame:
    df = pd.read_sql("SELECT * FROM meter_hourly ORDER BY ts", con)
    df.index = pd.to_datetime(df.pop("ts"), unit="s")
    return df


# source health ------------------------------------------------------
def record(con, source: str, ok: bool, error: str = "") -> None:
    now = pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    row = con.execute("SELECT failures, last_ok FROM source_status WHERE source=?", (source,)).fetchone()
    fails = 0 if ok else (row[0] if row else 0) + 1
    last_ok = now if ok else (row[1] if row else None)
    con.execute("INSERT OR REPLACE INTO source_status VALUES (?,?,?,?,?)", (source, last_ok, now, fails, error[:300]))
    con.commit()


def status(con) -> dict:
    return {s: {"last_ok": lo, "last_try": lt, "failures": f, "error": e}
            for s, lo, lt, f, e in con.execute("SELECT * FROM source_status")}


# master dataset (append-only) ---------------------------------------
def append_master(con, df: pd.DataFrame) -> int:
    """Append rows newer than the last stored hour; never rewrite. New columns are added as they appear.
    First fill marks rows 'rebuilt'; afterwards the newest hour is 'live' and any catch-up hours 'late'."""
    have = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='master_hourly'").fetchone()
    df = df.copy()
    df.index = df.index.strftime("%Y-%m-%d %H:%M")
    if have:
        (last,) = con.execute("SELECT MAX(time_utc) FROM master_hourly").fetchone()
        new = df[df.index > last] if last else df
        if new.empty:
            return 0
        new = new.assign(recorded=["late"] * (len(new) - 1) + ["live"])
        cols = {r[1] for r in con.execute("PRAGMA table_info(master_hourly)")}
        for c in new.columns:
            if c not in cols:
                con.execute(f'ALTER TABLE master_hourly ADD COLUMN "{c}"')
    else:
        new = df.assign(recorded="rebuilt")
        new.iloc[-1, new.columns.get_loc("recorded")] = "live"
    new.index.name = "time_utc"
    new.to_sql("master_hourly", con, if_exists="append", index=True, chunksize=5000)
    if not have:
        con.execute("CREATE UNIQUE INDEX IF NOT EXISTS master_time ON master_hourly(time_utc)")
    con.commit()
    return len(new)


def master(con) -> pd.DataFrame:
    if not con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='master_hourly'").fetchone():
        return pd.DataFrame()
    return pd.read_sql("SELECT * FROM master_hourly ORDER BY time_utc", con).set_index("time_utc")


def refresh_rebuilt(con, df: pd.DataFrame) -> int:
    """Replace the 'rebuilt' rows of the master dataset with freshly computed values (e.g. after new history
    arrives). Rows recorded 'live' or 'late' are left exactly as they were written."""
    if not con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='master_hourly'").fetchone():
        return 0
    old = master(con)
    keep = old[old.recorded != "rebuilt"]
    df = df.copy()
    df.index = df.index.strftime("%Y-%m-%d %H:%M")
    redo = df[df.index.isin(old.index[old.recorded == "rebuilt"])].assign(recorded="rebuilt")
    new = pd.concat([redo, keep]).sort_index()
    new.index.name = "time_utc"
    con.execute("DROP TABLE master_hourly")
    new.to_sql("master_hourly", con, index=True, chunksize=5000)
    con.execute("CREATE UNIQUE INDEX IF NOT EXISTS master_time ON master_hourly(time_utc)")
    con.commit()
    return len(redo)


def get_meta(con, k: str):
    r = con.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
    return r[0] if r else None


def set_meta(con, k: str, v: str) -> None:
    con.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (k, v)); con.commit()


def add_fg_obs(con, source: str, t: pd.Timestamp, value: float) -> None:
    con.execute("INSERT OR REPLACE INTO fear_greed_obs VALUES (?,?,?)", (source, int(pd.Timestamp(t).timestamp()), float(value)))
    con.commit()


def fg_obs(con, source: str) -> pd.Series:
    """Fear & Greed readings by the time they were read. Daily rows stored before readings were time-stamped
    (17-18 Dec 2026) count from 05:00 UTC that day: both had been read by then (17 Dec at 04:59, 18 Dec at 01:16),
    so the history never uses a reading before it existed."""
    df = pd.read_sql("SELECT ts, value FROM fear_greed_obs WHERE source=? ORDER BY ts", con, params=(source,))
    s = pd.Series(df.value.to_numpy(), pd.to_datetime(df.ts, unit="s"), dtype=float)
    d = fg(con, source)
    seen = set(s.index.normalize())
    legacy = pd.Series({t + pd.Timedelta(hours=5): v for t, v in d.items() if t not in seen}, dtype=float)
    return pd.concat([legacy, s]).sort_index() if len(legacy) else s


# Rules in force when each live/late row was written before rule_version was stored (from the GitHub run history):
# 18 Dec 04:00 was written at 04:08 UTC (launch rules), 05:00 at 05:15 (funding unscored, deployed 05:15),
# 06:00 at 06:22 (F&G every 6h, deployed 06:22); everything up to 22 Dec 07:00 (written 07:02, before the
# part E change was deployed at 07:02:33) used those rules.
_LEGACY_RULES = [("2026-12-18 04:00", "2026-12-17"), ("2026-12-18 05:00", "2026-12-18a"), ("2026-12-22 07:00", "2026-12-18b")]


def fill_rule_versions(con, current: str) -> int:
    """Fill rule_version and candle_close_utc where empty, without touching any other value. Rebuilt rows follow the current
    rules; live/late rows written before the column existed get the rules that were in force when written."""
    cols = {r[1] for r in con.execute("PRAGMA table_info(master_hourly)")}
    if not cols:
        return 0
    if "rule_version" not in cols:
        con.execute('ALTER TABLE master_hourly ADD COLUMN "rule_version"')
    n = con.execute("UPDATE master_hourly SET rule_version=? WHERE rule_version IS NULL AND recorded='rebuilt'", (current,)).rowcount
    lo = ""
    for hi, ver in _LEGACY_RULES:
        n += con.execute("UPDATE master_hourly SET rule_version=? WHERE rule_version IS NULL AND recorded!='rebuilt' "
                         "AND time_utc>? AND time_utc<=?", (ver, lo, hi)).rowcount
        lo = hi
    n += con.execute("UPDATE master_hourly SET rule_version=? WHERE rule_version IS NULL", (current,)).rowcount
    if "candle_close_utc" not in cols:
        con.execute('ALTER TABLE master_hourly ADD COLUMN "candle_close_utc"')
    n += con.execute("UPDATE master_hourly SET candle_close_utc=time_utc WHERE candle_close_utc IS NULL").rowcount
    con.commit()
    return n
