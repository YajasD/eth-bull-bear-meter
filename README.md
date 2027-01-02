# ETH Bull/Bear Meter: live website

**Live site:** https://yajasd.github.io/eth-bull-bear-meter/ (updates every hour)

**Master dataset (hourly, all inputs, no lookahead):** https://yajasd.github.io/eth-bull-bear-meter/data/eth_meter_master.csv.gz · [column guide](https://yajasd.github.io/eth-bull-bear-meter/data/eth_meter_master_columns.md)

The site shows one ETH meter from 0 (extremely bearish) to 100 (extremely bullish). It is recalculated after every hourly close and follows `ETH_Bull_Bear_Meter_Spec.md` v1.0. The job runs at minute 1 of every UTC hour. Each run:

1. fetches the newly **closed** ETHUSDT 1h candles from Binance and appends them to SQLite (`candles_1h`);
2. fetches funding (Binance, with OKX → Bybit → Hyperliquid as fallbacks), Ethereum Fear & Greed (ethereumfear.com only) and US spot ETH ETF flows (Farside Investors' daily table; SoSoValue if `SOSO_API_KEY` is set), and stores them;
3. recomputes meter v1 (A–E, exactly as backtested) and v2 (v1's weights plus F sentiment and G ETF flows, both provisional; part E counts only in deep drawdowns with 2+ reversal signs, scored (signs − 1) / 5; ETF flows scored in ETH) and appends the new reading to `meter_hourly` (readings are never rewritten);
4. writes `site/data/{latest,history,alerts,validation,structure}.json`. The static page reads these files and re-checks them every 5 minutes.

```
ethmeter/core.py       pure meter logic (A–E is a line-for-line port of eth_meter.py, plus F)
ethmeter/explain.py    value text + one-line reason per input
ethmeter/alerts.py     section-5 alerts: conditions, rising-edge events, 24h cooldown
ethmeter/validate.py   section-7 validation (bands, long-only ≥ 60, correlations)
ethmeter/structure.py  market structure + plain-English thesis per timeframe — display only, not scored
ethmeter/master.py     master dataset: one row per hour with every input known at that hour (append-only), published as site/data/eth_meter_master.csv.gz
ethmeter/etf.py        ETF flows section: latest day, 7/30-day totals, earlier windows, streak, trend text, 90-day bars
ethmeter/situation.py  "Right now" blurb and support/resistance ladder from swing points — display only
ethmeter/sources.py    HTTP fetchers (stdlib urllib only)
ethmeter/store.py      SQLite tables from spec section 10
ethmeter/pipeline.py   fetch → store → compute → JSON
site/index.html        the website (gauge, parts, indicators, alerts, history chart, methodology)
tests/                 parity with reference/eth_meter.py, part-F rules, no-lookahead alignment
```

Needs Python 3.10+ with pandas and numpy only.

## 1. Run the acceptance test first (spec section 9)

```bash
pip install -r requirements.txt
python -m ethmeter acceptance --csv ETHUSDT_1h.csv
```
Expected result: `meter 9.3 / 100 (Extremely bearish)`, `A −1.000 B −0.973 C −0.980 D −1.000 E +0.167`, for both the full history and the last 250 days, then `ACCEPTANCE PASS`. `python tests/test_parity.py` checks that parts A–E match `reference/eth_meter.py` to 1e-12.

## 2a. Host free on GitHub (Actions + Pages) — public repo

1. Push this folder to a **public** GitHub repository (Actions minutes are free and unlimited on public repos).
2. **Settings → Pages → Build and deployment → Source: GitHub Actions.**
3. **Actions → ETH meter hourly → Run workflow** once. The first run downloads Binance **spot** ETHUSDT 1h candles from June 2019 to the last closed hour, loads the ETF flow history in `data/eth_etf_flows.csv`, pulls funding and Fear & Greed, computes everything and publishes. Takes a few minutes.
4. The site is at `https://<user>.github.io/<repo>/`. From then on it runs at minute 1 of every hour (GitHub may start it a few minutes late at busy times).

What happens every hour: new closed candles are appended, funding and Fear & Greed are refreshed, the ETF table is checked (every run until yesterday's US row is complete, usually by 08:00 UTC = 13:30 IST, then every 6 hours), the meter is recomputed and the page redeployed. The database lives gzipped on a `data` branch, force-pushed as one commit so the repo doesn't grow. If a whole data feed fails 3 runs in a row the run turns red and GitHub e-mails you. A keep-alive commit every 45 days stops GitHub pausing the schedule on a quiet repo.

**Spot vs your CSV:** the research CSV is Binance's ETHUSDT *perpetual* (volume ~5–6× spot; first candle 27 Nov 2019). The live site uses spot throughout, as the spec says, so readings can differ slightly from the research numbers. Check the acceptance hour on spot with `python -m ethmeter reading --at "2026-12-07 00:00"`.

**Region:** GitHub runners are in the US, where `fapi.binance.com` is blocked. Binance ETH funding history (Jan 2020 to last month) is loaded from Binance's public archive (data.binance.vision, monthly files), and the most recent weeks come from a fallback (OKX, Bybit or Hyperliquid); F2 (shown, not scored) uses that spliced series. Farside may also refuse requests from data-centre IPs; if so, G goes stale (shown on the page) and a free SoSoValue API key added as the repo secret `SOSO_API_KEY` takes over.

## 2b. Or run on any server / your own machine with cron

```bash
python -m ethmeter bootstrap --csv ETHUSDT_1h.csv     # or no --csv: downloads from Binance
# crontab -e   (minute 1 of every hour)
1 * * * * cd /path/eth-meter && python -m ethmeter update >> meter.log 2>&1 && python -m ethmeter health
```
Serve `site/` with any static web server (nginx, Caddy, `python -m http.server -d site`).

## Preview from a CSV (no network)

```bash
python -m ethmeter snapshot --csv ETHUSDT_1h.csv   # writes site/data, then: python -m http.server -d site
```

## Importing history (open items 1–2)

```bash
python -m ethmeter import-etf --csv eth_etf_flows.csv      # date,flow_musd — the Farside history since 23 Jul 2024 is in data/
```

```bash
python -m ethmeter import-fg --csv ethfear_history.csv --source ethereumfear     # date,value
python -m ethmeter import-funding --csv binance_funding.csv --exchange binance --unit ms   # fundingTime,rate (fraction)
```
F&G: ethereumfear.com only, read every 6 hours and used from the moment it is read (each reading is stored with its time). It publishes no history; the fresh-spike rule needs 10 days of readings. If you have past ethereumfear.com readings, import them with `import-fg`. F2 uses its 365-day percentile once 180 days of funding exist. Before that it uses the fixed thresholds only.

## Design decisions (where the spec left room)

- **v2 with missing F:** if F&G or funding is missing or stale (F&G older than 4 days, funding older than 1 day), that input isn't scored. If F has no inputs, it drops out and the other weights are rescaled.
- **F1 "fresh spike":** a day ≥ 70 whose previous 10 days were all < 70. F1 = −1 for 7 days after it. Otherwise −0.5 if ≥ 75, +0.5 if ≤ 20.
- **F2 (funding) is display-only since 18 Dec 2026:** on Binance 2020–26 history, contrarian funding pointed the wrong way and added nothing beyond the price parts, so it no longer counts towards part F. It is still computed, shown, stored in the master dataset and used for the context alerts.
- **Alerts:** fire on the rising edge. A re-trigger within 24h of the end extends the same episode. The long filter uses 00:00 UTC readings. The 4h trend signal and capitulation stay visible for 24h.
- **Stored history** is by reading time (candle open + 1h). JSON timestamps are reading times in UTC; the page also shows IST.

## Not yet verified

The workspace this was built in had no internet access, so the fetchers in `sources.py` were written to each API's documented format but haven't run against the live endpoints. The ethereumfear.com reader matches the page as served in Dec 2026 (title, og:title and heading all carry the number). If the layout changes it fails safely: F1 goes stale and v2 rescales without it. Check the first live run's log and `sources` in `latest.json`. Part F remains provisional until the section-7 validation is run on full history.

Research, not financial advice.

## For bots and agents

- **Uncached latest reading.** GitHub Pages caches `data/latest.json` for 10 minutes. The same file is saved to the
  `data` branch on every run; read it through the GitHub API (cached at most 60 seconds, 60 requests/hour without a token):
  `curl -H "Accept: application/vnd.github.raw" https://api.github.com/repos/YajasD/eth-bull-bear-meter/contents/latest.json?ref=data`
- **One record per hour.** Once an hour is in the master file, `latest.json` publishes exactly that row's meter, part and
  input scores, weights and `rule_version` (`recorded_as` says live/late), even if a later run re-publishes it.
- **Hour labels.** `as_of`, `candle_close_utc` and the master file's `time_utc` / `candle_close_utc` are all the close of
  the hourly candle (UTC); `candle_open_utc` is one hour earlier.
- **Rules.** `rule_version` in `latest.json` and in every master row; changes are listed in `data/rules_changelog.json`
  (also on the `data` branch). `v2_previous_rules` in `latest.json` gives v2 under the previous rules for two weeks after a change.
- **Checks.** `checks` in `latest.json`: Binance close vs Coinbase ETH-USD (flag only, 1% threshold), the Fear & Greed
  value with when it was read, and the ETF trading day with when it was fetched and any rows rejected by the
  plausibility checks (total beyond $2bn a day, or not matching the sum of the funds).

## Integrity: the record is never rewritten

- **Permanent readings:** every reading recorded live (or late, after a missed hour) is permanent. Before anything is
  saved, the hourly job checks that every permanent reading is still identical, value for value. If not, it saves and
  publishes nothing and opens an alert issue.
- **Ledger:** each permanent reading is also appended to `ledger/YYYY-MM.csv` on the `ledger` branch. It is
  hash-chained (each line carries the hash of the one before) and pushed normally, never forced. The database must
  match it exactly. Protect the branch in Settings → Branches (block force pushes and deletion).
- **Reconstructed history** (`rebuilt` rows) changes only when the scoring rules change; any other change raises a warning.
- **No rebuild on a failed download:** if the saved database can't be downloaded, the job stops. It starts from
  scratch only when GitHub confirms no database exists.
- **Snapshots:** a dated copy of the database is attached each day to the `db-snapshots` release (last 30 days + the
  1st of each month).
- **Watchdog:** a separate workflow checks what is published (freshness, the integrity report, the ledger chain,
  and the live reading and master file against the ledger) after every update and at :27 each hour. Any problem
  opens an issue labelled `meter-alert`, which closes itself once all checks pass again.
- **Status:** `data/integrity.json` (also on the `data` branch); the site shows a red banner if anything is off.
