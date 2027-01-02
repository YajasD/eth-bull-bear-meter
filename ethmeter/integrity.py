"""Integrity guards for the meter's record.

The master dataset is the source of truth other systems trade on, so:
  * permanent rows (recorded 'live' or 'late') must never change, value for value;
  * every permanent row is also written to an append-only, hash-chained ledger (its own git branch,
    never force-pushed), and the database must always agree with it;
  * reconstructed ('rebuilt') history may only change when the scoring rules change (MODEL_VERSION).

A hard problem stops the hourly job before anything is saved or published; the owner is alerted.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path

import pandas as pd

from . import core

# ------------------------------------------------------------------ helpers
METER_COLS = ["meter_v1", "meter_v2", "label_v1", "label_v2", "rule_version",
              *[f"v1_{p}" for p in "ABCDE"], *[f"v2_{p}" for p in "ABCDEFG"], *[f"w2_{p}" for p in "ABCDEFG"]]


def _fmt(v) -> str:
    """Exact, stable text for a stored value (floats round-trip exactly with repr)."""
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):  # numpy scalar -> plain Python value
        v = v.item()
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, float)):
        return repr(float(v))
    return str(v)


def _same(a, b) -> bool:
    return _fmt(a) == _fmt(b)


def permanent(m: pd.DataFrame) -> pd.DataFrame:
    return m[m.recorded != "rebuilt"] if len(m) else m


def rebuilt_fingerprint(m: pd.DataFrame) -> str:
    """Hash of the meter values of all rebuilt rows (what a reader of history sees)."""
    if not len(m):
        return ""
    r = m[m.recorded == "rebuilt"]
    cols = [c for c in METER_COLS if c in r.columns]
    h = hashlib.sha256()
    for t, row in zip(r.index, r[cols].itertuples(index=False)):
        h.update(("|".join([t, *map(_fmt, row)]) + "\n").encode())
    return h.hexdigest()


# ------------------------------------------------------------------ snapshot / check
def snapshot(con, path: str) -> dict:
    """Record the permanent rows and the rebuilt fingerprint before the run changes anything."""
    from . import store
    m = store.master(con)
    p = permanent(m)
    p.to_pickle(path)
    meta = {"model_version": store.get_meta(con, "model_version"), "rebuilt": rebuilt_fingerprint(m),
            "permanent_rows": int(len(p))}
    Path(path + ".json").write_text(json.dumps(meta))
    return meta


def check_permanent(before: pd.DataFrame, after: pd.DataFrame) -> list[str]:
    """Every permanent row that existed before must still exist, still be permanent, and be identical."""
    problems = []
    if not len(before):
        return problems
    missing = before.index.difference(after.index)
    if len(missing):
        problems.append(f"{len(missing)} permanent readings disappeared (first: {missing[0]})")
    common = before.index.intersection(after.index)
    a = after.loc[common]
    demoted = a.index[a.recorded == "rebuilt"]
    if len(demoted):
        problems.append(f"{len(demoted)} permanent readings were re-labelled as rebuilt (first: {demoted[0]})")
    changed = []
    for c in before.columns:
        if c not in a.columns:
            problems.append(f"column {c} disappeared from the master dataset")
            continue
        for t, x, y in zip(common, before.loc[common, c], a[c]):
            if not _same(x, y):
                changed.append((t, c, _fmt(x), _fmt(y)))
    if changed:
        t, c, x, y = changed[0]
        problems.append(f"{len(changed)} values in permanent readings changed (first: {t} {c} {x} -> {y})")
    return problems


# ------------------------------------------------------------------ ledger
LEDGER_FIELDS = ["candle_close_utc", "recorded", "rule_version", "close", "meter_v1", "label_v1",
                 "meter_v2", "label_v2", *[f"v1_{p}" for p in "ABCDE"], *[f"v2_{p}" for p in "ABCDEFG"],
                 *[f"w2_{p}" for p in "ABCDEFG"]]
HEADER = [*LEDGER_FIELDS, "written_utc", "prev_hash", "hash"]
GENESIS = "0" * 64


def _hash(prev: str, fields: list[str], written: str) -> str:
    return hashlib.sha256("|".join([prev, *fields, written]).encode()).hexdigest()


def ledger_load(d: str) -> pd.DataFrame:
    files = sorted(Path(d).glob("ledger/*.csv")) if d else []
    rows = []
    for f in files:
        with open(f, newline="") as fh:
            rows += list(csv.DictReader(fh))
    return pd.DataFrame(rows, columns=HEADER, dtype=str).fillna("")


def ledger_verify(led: pd.DataFrame) -> list[str]:
    """The chain must be unbroken and every hash must match its line."""
    prev, problems = GENESIS, []
    last_t = ""
    for i, r in led.iterrows():
        fields = [r[f] for f in LEDGER_FIELDS]
        if r.prev_hash != prev:
            problems.append(f"ledger chain broken at {r.candle_close_utc} (line {i + 1})")
            break
        if _hash(prev, fields, r.written_utc) != r.hash:
            problems.append(f"ledger line altered at {r.candle_close_utc} (line {i + 1})")
            break
        if r.candle_close_utc <= last_t:
            problems.append(f"ledger out of order at {r.candle_close_utc}")
            break
        prev, last_t = r.hash, r.candle_close_utc
    return problems


def ledger_vs_master(led: pd.DataFrame, m: pd.DataFrame) -> list[str]:
    """Every ledger line must match the database exactly, and every permanent row must be in the ledger
    (apart from rows newer than the ledger's last line, which are about to be appended)."""
    problems = []
    if not len(led):
        return problems
    perm = permanent(m)
    bad, missing_db = [], []
    for _, r in led.iterrows():
        t = r.candle_close_utc
        if t not in m.index:
            missing_db.append(t); continue
        row = m.loc[t]
        for f in LEDGER_FIELDS[1:]:
            if f in row.index and _fmt(row[f]) != r[f]:
                bad.append((t, f, r[f], _fmt(row[f]))); break
    if missing_db:
        problems.append(f"{len(missing_db)} ledger readings are missing from the database (first: {missing_db[0]})")
    if bad:
        t, f, x, y = bad[0]
        problems.append(f"{len(bad)} readings differ from the ledger (first: {t} {f} ledger {x}, database {y})")
    last = led.candle_close_utc.iloc[-1]
    gaps = perm.index[(perm.index <= last) & ~perm.index.isin(led.candle_close_utc)]
    if len(gaps):
        problems.append(f"{len(gaps)} permanent readings are not in the ledger (first: {gaps[0]})")
    return problems


def ledger_append(d: str, m: pd.DataFrame, now: pd.Timestamp) -> int:
    """Append permanent rows newer than the ledger's last line, in time order, hash-chained."""
    led = ledger_load(d)
    last = led.candle_close_utc.iloc[-1] if len(led) else ""
    prev = led.hash.iloc[-1] if len(led) else GENESIS
    new = permanent(m)
    new = new[new.index > last].sort_index()
    written = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    n = 0
    for t, row in new.iterrows():
        fields = [t, *[_fmt(row.get(f)) for f in LEDGER_FIELDS[1:]]]
        h = _hash(prev, fields, written)
        f = Path(d) / "ledger" / f"{t[:7]}.csv"
        f.parent.mkdir(parents=True, exist_ok=True)
        fresh = not f.exists()
        with open(f, "a", newline="") as fh:
            w = csv.writer(fh)
            if fresh:
                w.writerow(HEADER)
            w.writerow([*fields, written, prev, h])
        prev, n = h, n + 1
    return n


# ------------------------------------------------------------------ the check run by the hourly job
def run_check(con, before_path: str, ledger_dir: str | None, out: str, append: bool) -> int:
    """0 = all good, 1 = hard problem (do not save or publish), 2 = warning (save, but alert)."""
    from . import store
    now = pd.Timestamp.now("UTC").tz_localize(None)
    m = store.master(con)
    checks, hard, warn = [], [], []

    def add(name, probs, severity="hard", ok_detail=""):
        checks.append({"check": name, "ok": not probs, "detail": "; ".join(probs) or ok_detail})
        (hard if severity == "hard" else warn).extend(probs)

    before = pd.read_pickle(before_path) if before_path and os.path.exists(before_path) else pd.DataFrame()
    meta = json.loads(Path(before_path + ".json").read_text()) if before_path and os.path.exists(before_path + ".json") else {}
    add("Permanent readings unchanged", check_permanent(before, m),
        ok_detail=f"{len(permanent(m))} live/late readings, none changed")
    rules_changed = meta.get("model_version") != core.MODEL_VERSION
    fp = rebuilt_fingerprint(m)
    rb = [] if (rules_changed or not meta or fp == meta.get("rebuilt")) else \
        ["reconstructed history changed although the scoring rules did not"]
    add("Reconstructed history unchanged unless rules change", rb, severity="warn",
        ok_detail="rules changed: history recomputed" if rules_changed and meta else "unchanged")

    led_rows = 0
    if ledger_dir is not None:
        led = ledger_load(ledger_dir)
        lp = ledger_verify(led) + ledger_vs_master(led, m)
        if not lp and append:
            ledger_append(ledger_dir, m, now)
            led = ledger_load(ledger_dir)
            lp = ledger_verify(led) + ledger_vs_master(led, m)
        led_rows = len(led)
        add("Ledger intact and matching", lp,
            ok_detail=f"{led_rows} readings, chain verified, last {led.candle_close_utc.iloc[-1] if led_rows else '-'}")

    status = "problem" if hard else "warning" if warn else "ok"
    report = {"checked_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "status": status, "checks": checks,
              "permanent_readings": int(len(permanent(m))), "ledger_readings": led_rows,
              "rule_version": core.RULE_VERSION}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=1))
    for c in checks:
        print(("ok      " if c["ok"] else "PROBLEM ") + c["check"] + ": " + c["detail"])
    return 1 if hard else 2 if warn else 0
