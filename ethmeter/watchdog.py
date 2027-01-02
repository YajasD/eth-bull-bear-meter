"""Independent watchdog: checks what is actually published, without using the hourly job's database.

  * the live reading is fresh (an hourly close no more than ~2 hours old);
  * the hourly job's own integrity report says everything is fine;
  * the ledger's hash chain is unbroken;
  * the published reading and the published master file agree with the ledger, line for line.

Writes a JSON report; exit code 1 if anything is off.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import urllib.request
from pathlib import Path

import pandas as pd

from . import integrity

REPO = os.environ.get("GITHUB_REPOSITORY", "YajasD/eth-bull-bear-meter")
PAGES = "https://yajasd.github.io/eth-bull-bear-meter/data/"
MAX_AGE = pd.Timedelta(hours=2, minutes=10)


def _get(url: str, raw_api: bool = False) -> bytes:
    h = {"User-Agent": "eth-meter-watchdog"}
    if raw_api:
        h["Accept"] = "application/vnd.github.raw"
        if os.environ.get("GH_TOKEN"):
            h["Authorization"] = "Bearer " + os.environ["GH_TOKEN"]
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
        return r.read()


def _api_file(name: str) -> bytes:
    return _get(f"https://api.github.com/repos/{REPO}/contents/{name}?ref=data", raw_api=True)


def run(ledger_dir: str, out: str) -> int:
    now = pd.Timestamp.now("UTC").tz_localize(None)
    checks = []

    def add(name, probs, ok_detail=""):
        checks.append({"check": name, "ok": not probs, "detail": "; ".join(probs) or ok_detail})

    led = integrity.ledger_load(ledger_dir)
    add("Ledger chain", integrity.ledger_verify(led), f"{len(led)} readings verified")
    by_t = led.set_index("candle_close_utc") if len(led) else None

    # 1. freshness + the live reading agrees with the ledger
    try:
        lj = json.loads(_api_file("latest.json"))
        t = pd.Timestamp(lj["candle_close_utc"]).tz_localize(None)
        probs = [] if now - t <= MAX_AGE else [f"latest reading is from {t:%Y-%m-%d %H:%M} UTC, {(now - t).total_seconds() / 3600:.1f} hours ago"]
        add("Live reading is fresh", probs, f"last hourly close {t:%Y-%m-%d %H:%M} UTC")
        key = t.strftime("%Y-%m-%d %H:%M")
        probs = []
        if by_t is not None and key in by_t.index:
            r = by_t.loc[key]
            for v in ("v1", "v2"):
                if round(float(r[f"meter_{v}"]), 1) != lj[v]["meter"] or r[f"label_{v}"] != lj[v]["label"]:
                    probs.append(f"{v} published {lj[v]['meter']} {lj[v]['label']} but ledger has {float(r[f'meter_{v}']):.1f} {r[f'label_{v}']}")
            if r.rule_version != lj.get("rule_version"):
                probs.append(f"rule_version published {lj.get('rule_version')} but ledger has {r.rule_version}")
        elif by_t is not None and len(led) and key > led.candle_close_utc.iloc[-1]:
            probs.append(f"reading {key} is published but not yet in the ledger")
        add("Live reading matches the ledger", probs, f"{key} matches")
    except Exception as e:  # noqa: BLE001
        add("Live reading is fresh", [f"could not read latest.json: {e}"])

    # 2. the hourly job's own integrity report
    try:
        rep = json.loads(_api_file("integrity.json"))
        bad = [c["check"] + ": " + c["detail"] for c in rep.get("checks", []) if not c["ok"]]
        add("Hourly job's integrity report", bad if rep.get("status") != "ok" else [],
            f"status ok at {rep.get('checked_at')}")
    except Exception as e:  # noqa: BLE001
        add("Hourly job's integrity report", [f"could not read integrity.json: {e}"])

    # 3. the published master file agrees with the ledger, line for line
    try:
        m = pd.read_csv(io.BytesIO(gzip.decompress(_get(PAGES + "eth_meter_master.csv.gz"))), dtype={"time_utc": str},
                        low_memory=False)
        m = m.set_index("time_utc")
        upto = led[led.candle_close_utc <= m.index.max()] if len(led) else led
        probs, bad = [], []
        for _, r in upto.iterrows():
            t = r.candle_close_utc
            if t not in m.index:
                bad.append(f"{t} missing"); continue
            row = m.loc[t]
            if str(row["recorded"]) != r.recorded:
                bad.append(f"{t} recorded {row['recorded']} vs {r.recorded}"); continue
            for f in ("meter_v1", "meter_v2", "close"):
                if abs(float(row[f]) - float(r[f])) > 1e-5:  # the published CSV rounds to 6 decimals
                    bad.append(f"{t} {f} {row[f]} vs ledger {r[f]}"); break
        if bad:
            probs.append(f"{len(bad)} published master rows differ from the ledger (first: {bad[0]})")
        add("Published master file matches the ledger", probs, f"{len(upto)} readings match")
    except Exception as e:  # noqa: BLE001
        add("Published master file matches the ledger", [f"could not read the master file: {e}"])

    ok = all(c["ok"] for c in checks)
    report = {"checked_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "status": "ok" if ok else "problem", "checks": checks}
    Path(out).write_text(json.dumps(report, indent=1))
    for c in checks:
        print(("ok      " if c["ok"] else "PROBLEM ") + c["check"] + ": " + c["detail"])
    return 0 if ok else 1
