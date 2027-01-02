"""Command line. Run `python -m ethmeter --help`.

  python -m ethmeter bootstrap --csv ETHUSDT_1h.csv   # load history (or omit --csv to download from Binance)
  python -m ethmeter update                           # the hourly job: fetch, append, recompute, write site/data
  python -m ethmeter acceptance --csv ETHUSDT_1h.csv  # spec section 9 check (meter 9.3 on 2026-12-07 01:00 UTC)
  python -m ethmeter import-fg --csv fg.csv --source ethereumfear
  python -m ethmeter import-funding --csv funding.csv --exchange binance
  python -m ethmeter import-etf --csv eth_etf_flows.csv          # date,flow_musd
  python -m ethmeter health                           # exit 1 if a source failed 3 runs in a row
  python -m ethmeter reading --at "2026-12-07 00:00"  # v1 at a past hour, from the stored candles
  python -m ethmeter demo                             # site/data from SYNTHETIC data (preview only)
  python -m ethmeter snapshot --csv ETHUSDT_1h.csv    # site/data from a CSV only (no network)
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from . import core, pipeline, sample, store

DB, OUT = "eth.db", "site/data"


def read_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    ts = df.columns[0] if "timestamp" not in df else "timestamp"
    col = df[ts]
    df.index = (pd.to_datetime(col, unit="ms") if pd.api.types.is_numeric_dtype(col)
                else pd.to_datetime(col, utc=True).dt.tz_localize(None))
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def read_series(path: str, unit: str | None = None) -> pd.Series:
    """Two columns: time/date, value. Funding rates as fractions (0.0001 = 0.01%)."""
    df = pd.read_csv(path)
    t, v = df.columns[:2]
    idx = pd.to_datetime(df[t], unit=unit) if unit else pd.to_datetime(df[t], utc=True).dt.tz_localize(None)
    return pd.Series(df[v].astype(float).to_numpy(), idx).sort_index()


def print_reading(out: dict, version="v1") -> None:
    m, p = out["m1" if version == "v1" else "m2"], out["p1" if version == "v1" else "p2"]
    t = m.index[-1] + pd.Timedelta(hours=1)
    print(f"ETH bull/bear meter {version}, {t:%Y-%m-%d %H:%M} UTC, ETH ${out['features'].close.iloc[-1]:,.2f}")
    print(f"  meter {m.iloc[-1]:.1f} / 100  ({core.label(m.iloc[-1])})")
    print("  " + "   ".join(f"{k} {v:+.3f}" for k, v in p.iloc[-1].items() if pd.notna(v)))
    print(f"  24h ago {m.iloc[-25]:.0f} · 7d ago {m.iloc[-169]:.0f} · 30d ago {m.iloc[-721]:.0f}")


def cmd_bootstrap(a):
    con = store.connect(a.db)
    if a.csv:
        n = store.upsert_candles(con, read_csv(a.csv)); print(f"loaded {n} candles from {a.csv}")
    pipeline.fetch_candles(con)
    pipeline.fetch_funding(con)
    pipeline.fetch_fear_greed(con)
    pipeline.fetch_etf(con)
    return finish(con, a, full=True)


def cmd_update(a):
    con = store.connect(a.db)
    pipeline.fetch_candles(con)
    pipeline.fetch_funding(con)
    archive_rows = pipeline.fetch_binance_archive(con)
    pipeline.fetch_fear_greed(con)
    pipeline.fetch_etf(con)
    # Funding is display-only, so new archive months no longer trigger a recompute of reconstructed history;
    # history is recomputed only when the scoring rules change (MODEL_VERSION).
    return finish(con, a, full=False)


def finish(con, a, full: bool, refresh_history: bool = False):
    if store.last_candle(con) is None:
        print("no candles in the database: supply --csv or allow access to data-api.binance.vision"); return 1
    h, out, meta = pipeline.run_compute(con)
    added = store.append_meter(con, pipeline.meter_rows(out))
    print(f"appended {added} hourly readings")
    rows = pipeline.master_rows(h, out, meta)
    if store.get_meta(con, "model_version") != core.MODEL_VERSION:
        refresh_history = True  # rules changed: reconstructed history must follow the new rules
    if refresh_history:  # new history arrived: refresh the reconstructed rows; rows recorded live are never touched
        print(f"master dataset: refreshed {store.refresh_rebuilt(con, rows)} rebuilt rows")
    m_added = store.append_master(con, rows)
    if (filled := store.fill_rule_versions(con, core.RULE_VERSION)):
        print(f"master dataset: rule_version/candle_close_utc filled on {filled} rows")
    store.set_meta(con, "model_version", core.MODEL_VERSION)
    print(f"master dataset: appended {m_added} rows")
    print_reading(out, "v1"); print_reading(out, "v2")
    hour = out["m1"].index[-1].hour
    pipeline.write_site(a.out, h, out, meta, store.status(con), store.meter_history(con),
                        with_validation=full or hour == 23, master_df=store.master(con))
    return 0


def cmd_acceptance(a):
    h = core.regularize(read_csv(a.csv)).loc[:"2026-12-07 00:00"]
    ok = True
    for label_, data in (("full history", h), ("last 250 days", h.iloc[-250 * 24:])):
        out = core.compute(data)
        print(f"--- {label_}"); print_reading(out, "v1")
        m, p = out["m1"].iloc[-1], out["p1"].iloc[-1]
        exp = {"A": -1.0, "B": -0.973, "C": -0.980, "D": -1.0, "E": 0.167}
        ok &= abs(m - 9.3) < 0.05 and all(abs(p[k] - v) < 0.0005 for k, v in exp.items())
        ok &= abs(out["features"].close.iloc[-1] - 1431.08) < 0.005
    print("ACCEPTANCE", "PASS" if ok else "FAIL (expected meter 9.3, A -1.000 B -0.973 C -0.980 D -1.000 E +0.167)")
    return 0 if ok else 1


def cmd_import_fg(a):
    con = store.connect(a.db)
    s = read_series(a.csv)
    for t, v in s.items():  # a reading with only a date counts from 01:00 UTC that day
        store.add_fg_obs(con, a.source, t + pd.Timedelta(hours=1) if t == t.normalize() else t, v)
    print(f"imported {store.upsert_fg(con, a.source, s.groupby(lambda t: t.normalize()).last())} {a.source} readings")


def read_etf(path: str) -> pd.Series:
    df = pd.read_csv(path)
    return pd.Series(df.iloc[:, 1].astype(float).to_numpy(), pd.to_datetime(df.iloc[:, 0])).sort_index()


def cmd_import_etf(a):
    con = store.connect(a.db)
    print(f"imported {store.upsert_etf(con, 'farside', read_etf(a.csv))} ETF flow days")


def cmd_import_funding(a):
    con = store.connect(a.db)
    print(f"imported {store.upsert_funding(con, a.exchange, read_series(a.csv, a.unit))} {a.exchange} rows")


def cmd_health(a):
    """A data feed counts as down when every source for it failed 3+ runs in a row (fallbacks are fine)."""
    con = store.connect(a.db)
    st = store.status(con)
    groups = {"candles": ["binance_klines"], "funding": [k for k in st if k.startswith("funding_")],
              "fear & greed": [k for k in st if k.startswith("fg_")], "ETF flows": [k for k in st if k.startswith("etf_")]}
    code = 0
    for g, members in groups.items():
        fails = [st[m]["failures"] or 0 for m in members if m in st]
        if fails and min(fails) >= 3:
            code = 1
            print(f"FEED DOWN: {g} — " + "; ".join(f"{m}: {st[m]['error']}" for m in members if m in st))
    for k, v in st.items():
        if (v["failures"] or 0) >= 3 and code == 0:
            print(f"note: {k} failing ({v['failures']} runs), a fallback is covering it")
    return code


def cmd_demo(a):
    h = sample.candles()
    out = core.compute(h, sample.fear_greed(h), sample.funding(h))
    meta = {"fg_source": "sample", "funding_source": "sample",
            "hl_funding": pd.Series(dtype=float), "binance_funding": pd.Series(dtype=float)}
    status = {k: {"last_ok": None, "last_try": None, "failures": 0, "error": "sample data"} for k in ["binance_klines"]}
    pipeline.write_site(a.out, h, out, meta, status, None, sample=True)
    print_reading(out)
    print(f"wrote SAMPLE data to {a.out}")


def cmd_snapshot(a):
    """Build site/data from a CSV only (no network, no database): for previews and what-if checks."""
    h = core.regularize(read_csv(a.csv))
    etf = read_etf(a.etf_csv) if a.etf_csv else None
    out = core.compute(h, etf=etf)
    meta = {"fg_source": "none (CSV snapshot)", "funding_source": "none (CSV snapshot)",
            "etf_source": "Farside Investors (CSV)" if etf is not None else "none", "etf_flows": etf, "price": h.close,
            "hl_funding": pd.Series(dtype=float), "binance_funding": pd.Series(dtype=float)}
    end = h.index[-1] + pd.Timedelta(hours=1)
    note = (f"Snapshot from {a.csv.split('/')[-1]}: data up to {end:%d %b %Y %H:%M} UTC. "
            + ("ETF flows loaded; no funding or Fear & Greed yet, so v2 = parts A–E plus G." if etf is not None
               else "No funding or Fear & Greed loaded, so v2 equals v1."))
    pipeline.write_site(a.out, h, out, meta, {}, None, note=a.note or note)
    print_reading(out); print(f"wrote snapshot to {a.out}")


def cmd_rebuild(a):
    """Refresh the master dataset's reconstructed ('rebuilt') rows from all data now stored. Live rows are kept."""
    con = store.connect(a.db)
    h, out, meta = pipeline.run_compute(con)
    print(f"refreshed {store.refresh_rebuilt(con, pipeline.master_rows(h, out, meta))} rebuilt rows")


def cmd_reading(a):
    """Meter at a past hour from the database's candles (no network). --at is the candle OPEN time in UTC."""
    con = store.connect(a.db)
    h = core.regularize(store.candles(con)).loc[:a.at]
    print_reading(core.compute(h), "v1")


def cmd_integrity_snapshot(a):
    from . import integrity
    meta = integrity.snapshot(store.connect(a.db), a.path)
    print(f"integrity snapshot: {meta['permanent_rows']} permanent readings, rules {meta['model_version']}")
    return 0


def cmd_integrity_check(a):
    from . import integrity
    return integrity.run_check(store.connect(a.db), a.before, a.ledger_dir, a.report, a.append)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ethmeter", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=DB)
    ap.add_argument("--out", default=OUT)
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("bootstrap"); b.add_argument("--csv"); b.set_defaults(fn=cmd_bootstrap)
    sub.add_parser("update").set_defaults(fn=cmd_update)
    c = sub.add_parser("acceptance"); c.add_argument("--csv", required=True); c.set_defaults(fn=cmd_acceptance)
    g = sub.add_parser("import-fg"); g.add_argument("--csv", required=True)
    g.add_argument("--source", default="ethereumfear", choices=["ethereumfear"]); g.set_defaults(fn=cmd_import_fg)
    f = sub.add_parser("import-funding"); f.add_argument("--csv", required=True)
    f.add_argument("--exchange", default="binance"); f.add_argument("--unit", choices=["ms", "s"], default=None)
    f.set_defaults(fn=cmd_import_funding)
    sub.add_parser("health").set_defaults(fn=cmd_health)
    sub.add_parser("demo").set_defaults(fn=cmd_demo)
    sub.add_parser("rebuild-history").set_defaults(fn=lambda a: cmd_rebuild(a))
    rd = sub.add_parser("reading"); rd.add_argument("--at", required=True); rd.set_defaults(fn=cmd_reading)
    sn = sub.add_parser("snapshot"); sn.add_argument("--csv", required=True); sn.add_argument("--note")
    sn.add_argument("--etf-csv", help="date,flow_musd (daily US spot ETH ETF net flow, US$m)")
    ie = sub.add_parser("import-etf"); ie.add_argument("--csv", required=True); ie.set_defaults(fn=cmd_import_etf)
    sn.set_defaults(fn=cmd_snapshot)
    isn = sub.add_parser("integrity-snapshot", help="record permanent readings before the run")
    isn.add_argument("--path", required=True); isn.set_defaults(fn=cmd_integrity_snapshot)
    ic = sub.add_parser("integrity-check", help="verify permanent readings and the ledger after the run")
    ic.add_argument("--before", required=True); ic.add_argument("--ledger-dir")
    ic.add_argument("--append", action="store_true"); ic.add_argument("--report", required=True)
    ic.set_defaults(fn=cmd_integrity_check)
    wd = sub.add_parser("watchdog", help="independent check of what is published")
    wd.add_argument("--ledger-dir", required=True); wd.add_argument("--report", required=True)
    wd.set_defaults(fn=lambda a: __import__("ethmeter.watchdog", fromlist=["run"]).run(a.ledger_dir, a.report))
    a = ap.parse_args(argv)
    if not getattr(a, "fn", None):
        ap.print_help(); return 0
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
