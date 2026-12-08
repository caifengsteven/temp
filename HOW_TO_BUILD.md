# FLS Pair Trading — Complete Rebuild Guide (HOW_TO_BUILD)

> **Purpose of this document.** Recreate the entire FLS pair-trading system on a new
> computer from zero. It is written to be executed step by step by a human **or** fed to
> an AI coding agent that is rebuilding the system in another environment.
>
> **⚠️ SECURITY WARNING.** This document contains **plaintext credentials** (MySQL root
> password, broker/API keys, Gmail app password, IBKR login). They are reproduced because
> the originals are hardcoded in the source and the rebuild cannot work without them.
> Rotate every secret after the rebuild, and never commit this file to a public repo.

Legend:
- `<ROOT>` = the project root on the **target** machine. On the original machine:
  `/mnt/nas/data4/github project/jefferies project/FLS pair trading`
- `<JOINED>` = `/mnt/nas/data4/github project/jefferies project` (parent of `<ROOT>`)
- All times are **HKT (Asia/Hong_Kong, UTC+8)** unless stated otherwise.

---

## Table of contents

1. System overview
2. Host prerequisites
3. Repository layout — copy vs regenerate
4. External services & credentials
5. Path relocation (if `<ROOT>` differs)
6. Data layer (MySQL, Massive, warmup, research datasets)
7. Building the C++ engines
8. IB Gateway + IBC setup (US IB execution leg)
9. Python environment & research scripts
10. Email notifiers
11. Cron installation
12. Smoke tests & verification checklist
13. Daily operations runbook
14. Troubleshooting & known failure classes
15. Disaster recovery — what to copy from the old machine
16. Using this guide with an AI coding agent
17. Appendix A — exact cron block
18. Appendix B — engine parameters & artifacts
19. Appendix C — change log of applied fixes

---

## 1. System overview

### 1.1 Components

| Component | Directory | Language | Market & session | Scheduled (HKT) | Live price source |
|---|---|---|---|---|---|
| US paper trading | `cpp_trading_us/` | C++17 | US RTH 21:30–04:00; engine trades 21:30–24:00 | export 21:20 → start (chained); stop 04:05; download 07:00 | Massive REST snapshot (30 s poll) |
| US IB execution (paper IBKR) | `cpp_trading_us_ib/` | C++17 + IB API | same | start 21:25; stop 04:05 | Massive REST snapshot; orders via IB Gateway :4002 |
| A-share paper trading | `cpp_trading/` | C++17 | 09:30–15:00 | start 09:25; stop 15:05 | TickFlow REST quotes |
| A/H pair paper trading | `cpp_trading_ah/` | C++17 | 09:30–15:00 | warmup 09:20; start 09:26; stop 15:05 | TickFlow REST quotes |
| Japan NK225 paper | `cpp_trading_jp/` | C++17 + Python bridge | 08:00–10:30, 11:30–14:30 | start 07:55; stop 14:35 | yfinance → `prices.csv` (60 s) |
| TOPIX ex-NK225 paper | `cpp_trading_topix/` | C++17 + Python bridge | same | start 07:55; stop 14:35 | yfinance → `prices.csv` (60 s) |
| HK cross-sector paper | `cpp_trading_hk/` | C++17 + Python bridge | 09:30–16:00 | **DISABLED** (cron commented) | yfinance → `prices.csv` |
| US results email | `scripts/send_us_results.py` | Python | after US close | 05:30 Tue–Sat | reads `pnl_*.csv` |
| Japan results email | `scripts/send_japan_results.py` | Python | after JP close | 15:30 Mon–Fri | reads `pnl_*.csv` |
| Research / backtests | root `*.py` + `python/` | Python | on demand | — | MySQL / local CSV / parquet |
| Original MATLAB research | `programm/`, `S4_FLS/` | MATLAB | historical reference | — | Wind CSV exports |

### 1.2 Architecture

```
                       Massive REST API (api.massive.com)
                        │                          │
        1-min aggs (07:00 cron)          live snapshot (30 s poll)
                        ▼                          ▼
   MySQL 192.168.50.230:3306            cpp_trading_us/us_paper_trading ──► logs/, pnl_*.csv
   db: us_stock_sip_min_aggs                          ▲
                        │                             │ warmup_data/*.csv
                        └── export_warmup.py (21:20) ─┘

   Xvfb :99  ◄── start_ibgateway.sh ──► IB Gateway (IBC, paper, port 4002)
                                            ▲
                                            │ TWS API
                                     cpp_trading_us_ib/us_ib_trading

   TickFlow REST (api.tickflow.org) ──► cpp_trading, cpp_trading_ah
   hk_mins_data/ (Tushare)          ──► cpp_trading_ah/export_warmup.py
   J-Quants CSVs (jquant/data)      ──► cpp_trading_jp|topix/export_warmup.py
   yfinance ──► price_bridge.py ──► prices.csv ──► cpp_trading_jp|topix engines
```

### 1.3 Daily cron timeline (HKT, Mon–Fri unless noted)

```
07:00 (Tue–Sat)  daily_download.py ........... fetch prior US session 1-min aggs → MySQL
07:55            jp + topix start ............ warmup export, bridge, engine
09:20            cpp_trading_ah refresh_warmup
09:25            cpp_trading start
09:26            cpp_trading_ah start
14:35            jp + topix stop
15:05            cpp_trading + cpp_trading_ah stop
15:30            Japan results email
21:20            cpp_trading_us: export_warmup.py **then** start.sh (single chained job)
21:25            cpp_trading_us_ib start (IB Gateway + engine)
04:05 (Tue–Sat)  us + us_ib stop
05:30 (Tue–Sat)  US results email
```

---

## 2. Host prerequisites

### 2.1 Verified reference environment

| Item | Version on original machine |
|---|---|
| OS | Ubuntu 24.04.4 LTS, kernel 7.0.0-42-generic |
| Python | 3.12.3 (`/usr/bin/python3`) |
| g++ | 13.3.0 |
| CMake | 3.28.3 |
| libcurl | 8.5.0 |
| MySQL server | MariaDB/MySQL at `192.168.50.230:3306` (separate machine) |
| Timezone | `Asia/Hong_Kong` (mandatory — all schedules and engine gates use local time) |

### 2.2 Install system packages

```bash
sudo apt update
sudo apt install -y \
  build-essential cmake pkg-config \
  libcurl4-openssl-dev libssl-dev nlohmann-json3-dev \
  python3 python3-pip python3-venv \
  xvfb curl unzip rsync
```

Notes:
- `nlohmann-json3-dev` is **required** by `cpp_trading_us`, `cpp_trading_us_ib`,
  `cpp_trading`, `cpp_trading_ah` (they `#include <nlohmann/json.hpp>` and do **not**
  vendor it). `cpp_trading_jp`/`cpp_trading_topix` do not need it.
- `xvfb` is required by the IB Gateway headless setup.

### 2.3 Timezone (critical)

```bash
sudo timedatectl set-timezone Asia/Hong_Kong
date   # must print HKT
```

Every shell script, Python notifier and C++ engine derives market sessions from
**local time**. A UTC host breaks every gate (`21:30`, `09:30`, `08:00` …).

### 2.4 File-descriptor limit (recommended)

The old machine occasionally hit `OSError: [Errno 24] Too many open files` in cron jobs.
Raise the limit for the cron user:

```bash
# /etc/security/limits.conf
caifengsteven  soft  nofile  65536
caifengsteven  hard  nofile  65536
```

### 2.5 Outbound network requirements

| Destination | Port | Used by |
|---|---|---|
| `api.massive.com` | 443 | daily downloader + US engines (snapshot) |
| `api.tickflow.org` | 443 | A-share / A-H engines + AH warmup |
| `query*.finance.yahoo.com` (yfinance) | 443 | JP / TOPIX / HK price bridges |
| `api.jquants.com` | 443 | TOPIX warmup sector classification |
| `api.tushare.pro` | 443 | HK/A-share research downloads |
| `smtp.gmail.com` | 587 (STARTTLS) | email notifiers |
| `192.168.50.230:3306` | 3306 | MySQL (US warmup + research) |
| `127.0.0.1:4002` | loopback | IB Gateway ↔ `us_ib_trading` |

### 2.6 External data stores (outside `<ROOT>`)

| Path | Content | Required by |
|---|---|---|
| `<JOINED>/jquant/data/nk225_1min/` | J-Quants 1-min CSVs per NK225 ticker | `cpp_trading_jp/export_warmup.py` |
| `<JOINED>/jquant/data/topix_ex_nk225_1min/` | J-Quants 1-min CSVs, TOPIX ex-NK225 | `cpp_trading_topix/export_warmup.py` |
| `/mnt/nas/data4/github project/tickflow/a_share_1m_data/` | ~5,557 A-share 1-min parquet files | `run_ashare.py`, `run_explore.py` |

Copy these from the old machine (they are produced by external pipelines
`jquant/download_tick.py` and the tickflow pipeline — see §6.4).

---

## 3. Repository layout — copy vs regenerate

```
<ROOT>/
├── cpp_trading/            A-share paper engine (C++)          COPY  (rebuild binary)
├── cpp_trading_ah/         A/H paper engine (C++)              COPY  (rebuild binary)
├── cpp_trading_hk/         HK paper engine (C++, DISABLED)     COPY  (optional)
├── cpp_trading_jp/         NK225 engine (C++) + bridge         COPY  (rebuild binary)
├── cpp_trading_topix/      TOPIX engine (C++) + bridge         COPY  (rebuild binary)
├── cpp_trading_us/         US paper engine (C++) + pipeline    COPY  (rebuild binary)
├── cpp_trading_us_ib/      US IB execution (C++ + IB API)      COPY  (rebuild binary)
├── python/                 Research library (Python)           COPY
├── scripts/                Email notifiers + config            COPY
├── *.py (root)             Research entry points               COPY
├── fls_pair_data_*_5min/   Historical Wind CSVs (2010–2018)    COPY  (NOT regenerable)
├── a_daily_data/           Tushare A-share daily CSVs          COPY or REGENERATE
├── hk_mins_data/           Tushare HK 5-min CSVs               COPY or REGENERATE
├── *.csv.gz                Raw US SIP minute samples (May 26)  COPY (optional)
├── japan_backtest/         JP research scripts                 COPY (optional)
├── backtest_results/       Research scripts + outputs          COPY (optional)
├── programm/, S4_FLS/      Original MATLAB research            COPY (reference only)
├── CMakeLists/build dirs   Build outputs                        DO NOT COPY — regenerate
├── __pycache__/            Python bytecode                      DO NOT COPY
└── warmup_data/ (in each engine dir)
                            Generated warmup CSVs              REGENERATE (or copy for a quick start)
```

Copy command example (rsync, excludes junk):

```bash
rsync -a --exclude='__pycache__' --exclude='build/' --exclude='*.pid' \
  "/old/path/FLS pair trading/" "<ROOT>/"
```

---

## 4. External services & credentials

### 4.1 Credentials table (all locations are `file:line`)

| Secret | Value | Location |
|---|---|---|
| MySQL root password | `352471Cf!1` | `python/us_data.py:9-17`, `import_us_mins.py:9-18`, `cpp_trading_us/export_warmup.py:10-17`, `cpp_trading_us/daily_download.py:25-33` |
| Massive API key | `mkZGYpw4KrAEsla0pwv2yMoTJnncD8rz` | `cpp_trading_us/daily_download.py:19`, `cpp_trading_us/src/main.cpp:29`, `cpp_trading_us_ib/src/main.cpp:31` |
| TickFlow API key | `tk_1fbf4d2357234a17adf9c8a8c292a048` | `cpp_trading/src/main.cpp:87`, `cpp_trading_ah/src/main.cpp:43`, `cpp_trading_ah/export_warmup.py:8`, `cpp_trading_hk/price_bridge.py:22` |
| Tushare token | `bfd5b1c0e45f3c7288e35d6ac2a0f0cc55279b233b37c6980cb61ab3` | `download_hk_mins.py:7`, `download_a_daily.py:7`, `backtest_ah.py:10`, `backtest_ah_daily.py:11` |
| J-Quants API key | `Q-iNbm1KmCn3iKc2UhXssV2Or5vhKXP2xVzBYdkTjU0` (env `JQUANTS_API_KEY` overrides) | `cpp_trading_topix/export_warmup.py:24` |
| Gmail account (from/to) | `caifengsteven@gmail.com` | `scripts/email_config.py:9,11` |
| Gmail app password | `lmbw odfr yhbq vzka` | `scripts/email_config.py:10` |
| IBKR paper login | user `caifengsteven1979`, password `352471Cf` | `/opt/ibc/config.ini` (`IbLoginId`, `IbPassword`) |
| Sudo password (embedded in script) | `352471Cf` | `cpp_trading_us_ib/start_ibgateway.sh:19` |

**Rotate all of these after the rebuild** and update every occurrence listed above.

### 4.2 External service notes

- **Massive** (`https://api.massive.com`)
  - `/v2/aggs/ticker/{t}/range/1/minute/{from}/{to}?apiKey=…` — historical minute bars.
    Used by `daily_download.py` (07:00) and `import_us_mins.py`.
  - `/v2/snapshot/locale/us/markets/stocks/tickers?apiKey=…&tickers=A,B,C` — live batch
    snapshot. **The US engines require entitlement to this endpoint.** If the plan does
    not include it, the API returns `HTTP 403 {"status":"NOT_AUTHORIZED", ...}` and the
    engines silently run with `Prices=0/99` → `$0.00` results (this happened 2026-10-08 →
    2026-10-21). Verify entitlement before going live:
    ```bash
    curl -s -o /dev/null -w "%{http_code}\n" \
      "https://api.massive.com/v2/snapshot/locale/us/markets/stocks/tickers?apiKey=<KEY>&tickers=AAPL"
    # 200 = OK, 403 = plan/entitlement problem (engine cannot trade)
    ```
- **TickFlow** (`https://api.tickflow.org`): REST `x-api-key` header. WebSocket feed
  returns `403 NO_WS_PERMISSION` on the current plan — this is expected; engines fall
  back to REST polling.
- **Tushare** (`https://api.tushare.pro`): needs a valid token; HK minute download is
  heavily rate-limited (~35 s between requests).
- **J-Quants**: used only by TOPIX warmup (sector classification).
- **Gmail SMTP**: requires 2FA + app password (not the account password).

---

## 5. Path relocation (if `<ROOT>` differs)

The original system **hardcodes** the absolute path in many places. The simplest option
is to recreate the directory at the identical path. If you cannot, use the procedure
below.

### 5.1 Places that contain the absolute path (must all be updated)

| Area | Files |
|---|---|
| `cpp_trading_us/` | `start.sh:4`, `stop.sh:2`, `status.sh:2` |
| `cpp_trading_us_ib/` | `start.sh:4`, `stop.sh:2` |
| `cpp_trading/` | `start.sh:4`, `stop.sh:3`, `status.sh:3` |
| `cpp_trading_ah/` | `start.sh:4`, `stop.sh:2`, `status.sh:2`, `refresh_warmup.sh:3` |
| `cpp_trading_jp/` | `start.sh:4`, `stop.sh:2`, `status.sh:2`, `export_warmup.py:195` |
| `cpp_trading_topix/` | `start.sh:4`, `stop.sh:2`, `status.sh:2`, `export_warmup.py:252` |
| `scripts/` | `email_config.py:14` (`BASE_DIR`) |
| Crontab | every FLS line (Appendix A) |

### 5.2 Automated rewrite

From `<ROOT>` on the new machine:

```bash
OLD='/mnt/nas/data4/github project/jefferies project/FLS pair trading'
NEW="$(pwd)"
grep -rl --include='*.sh' --include='*.py' --include='*.cpp' --include='*.h' \
     -- "$OLD" . | while read -r f; do
  sed -i "s#${OLD}#${NEW}#g" "$f"
  echo "patched: $f"
done
```

Then update the crontab block (Appendix A) with the new paths, and update the two
**external** data paths if they changed too:

- `cpp_trading_jp/export_warmup.py:195` → `JQUANTS_DIR` (parent `jquant` path)
- `cpp_trading_topix/export_warmup.py:252` → `JQUANTS_DIR`
- `python/adata.py:8` → `DATA_DIR` (`tickflow/a_share_1m_data`)
- `japan_backtest/*.py`, `backtest_results/*.py` (optional research scripts) contain their
  own absolute paths — patch or ignore depending on whether you need backtests.

### 5.3 Sanity check

```bash
grep -rn "jefferies project/FLS pair trading" \
  --include='*.sh' --include='*.py' . | grep -v "$(pwd)" | head
# Expect no output (all rewritten), except the old-path strings in this document.
```

---

## 6. Data layer

### 6.1 MySQL — US minute database

- Host/port: `192.168.50.230:3306`, user `root`, password `352471Cf!1`.
- Database: `us_stock_sip_min_aggs`.
- Layout: **one table per month**, named `YYYYMM` (e.g. `202609`).
- Schema (created automatically by `daily_download.py` / `import_us_mins.py`):

```sql
CREATE TABLE `YYYYMM` (
  ticker       VARCHAR(20) NOT NULL,
  window_start BIGINT      NOT NULL,   -- epoch nanoseconds
  volume       DOUBLE,
  open         DOUBLE,
  close        DOUBLE,
  high         DOUBLE,
  low          DOUBLE,
  transactions INT,
  PRIMARY KEY (ticker, window_start)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
```

Prepare the server (on the MySQL host):

```sql
CREATE DATABASE IF NOT EXISTS us_stock_sip_min_aggs CHARACTER SET utf8mb4;
-- required for import_us_mins.py (LOAD DATA LOCAL INFILE)
SET GLOBAL local_infile = 1;
```

Choose **one** of these ways to fill it:

**Option A — restore a dump from the old machine (recommended, fastest):**
```bash
mysqldump -h 192.168.50.230 -u root -p352471Cf\!1 us_stock_sip_min_aggs \
  > us_stock_sip_min_aggs.sql
# on the new server:
mysql -h <new-host> -u root -p us_stock_sip_min_aggs < us_stock_sip_min_aggs.sql
```

**Option B — rebuild from the Massive REST API (needs a valid `aggs` entitlement):**
```bash
cd "<ROOT>/cpp_trading_us"
python3 daily_download.py --backfill      # 5 years, 2021-09 → now, resumable
python3 daily_download.py 2026-10-21      # single day
python3 daily_download.py                 # default: self-heal last 7 days
```
This fetches ~99 tickers × 1-minute bars; expect hours and HTTP 429 during heavy
throttling (the script retries with exponential backoff).

**Option C — import the provided raw samples (May 2026 only):**
```bash
cd "<ROOT>"
python3 import_us_mins.py                 # reads 2026-05-08/11/12.csv.gz
```

### 6.2 Warmup export (`cpp_trading_us/export_warmup.py`)

Converts MySQL 1-minute data into the CSVs the US engines load at startup.

- Reads the **last 6 monthly tables** (`MONTHS_BACK = 6`) for the 15 hardcoded sectors
  (`SECTOR_TICKERS`, ~99 unique tickers).
- Filters to US regular hours (`between_time("14:30","21:00")` UTC) and resamples to
  **5-minute** bars.
- Outputs, into `cpp_trading_us/warmup_data/`:
  - `<TICKER>.csv` — one `datetime,close` line per 5-min bar, no header.
  - `sectors.csv` — `sector,ticker1,ticker2,...` (14 lines).
- **Write order guarantees (fix applied 2026-10-01):** `sectors.csv` is written **first**
  via temp file + atomic `os.replace()`, and every ticker CSV is written atomically.
  Do not "simplify" these writes — non-atomic writes caused a missed trading session
  (see §14.2).

Verify:

```bash
cd "<ROOT>/cpp_trading_us"
python3 export_warmup.py
wc -l warmup_data/sectors.csv      # expect 15 lines (sector definitions)
ls warmup_data/*.csv | wc -l      # expect ~100 (99 tickers + sectors.csv)
ls warmup_data/*.tmp 2>/dev/null  # expect NO temp files
tail -3 warmup_data/AAPL.csv      # ISO datetime,close
```

The chained cron (§11) runs this automatically at **21:20** and only starts the engine
after it finishes.

### 6.3 Research datasets (Python backtests)

| Path | Format | Provenance | Rebuild action |
|---|---|---|---|
| `fls_pair_data_bank_2013_2018_5min/` etc. (6 dirs) | CSV, **no header**: `date(YYYY/MM/DD),time(HHMM),open,high,low,close,volume,amount` | Original MATLAB/Wind exports (`programm/`, `S4_FLS/`) | **COPY — cannot regenerate** |
| `a_daily_data/` | CSV header: `ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount` | `download_a_daily.py` (Tushare) | Regenerate: `python3 download_a_daily.py` |
| `hk_mins_data/` | CSV header: `ts_code,trade_time,open,close,high,low,vol,amount` | `download_hk_mins.py` (Tushare) | Regenerate: `python3 download_hk_mins.py` (slow, rate-limited) |
| `*.csv.gz` | gzip CSV: `ticker,volume,open,close,high,low,window_start(ns),transactions` | Massive API raw samples | Copy, or regenerate via MySQL |
| `ah_cache.pkl` / `ah_daily_cache.pkl` | pickle caches for A/H backtests | `backtest_ah*.py --download` | Regenerate or copy |
| `cpp_trading_us/warmup_data/` | see §6.2 | `export_warmup.py` | Regenerate (or copy for quick start) |

Only `run_all.py` uses the `fls_pair_data_*` dirs; `main_broker_*` and `white_wine_*`
are unused by any script.

### 6.4 External stores (J-Quants, TickFlow)

- `<JOINED>/jquant/data/nk225_1min/<code>.csv` and
  `…/topix_ex_nk225_1min/<code>.csv` — produced by `jquant/download_tick.py` /
  `download_nk225_1min.py` (J-Quants API). Copy the directories, or re-run those
  downloaders with a valid J-Quants key.
- `/mnt/nas/data4/github project/tickflow/a_share_1m_data/*.parquet` — produced by the
  separate tickflow pipeline (`/mnt/nas/data4/github project/tickflow/`). **Copy**;
  required by `run_ashare.py` and `run_explore.py`.

---

## 7. Building the C++ engines

### 7.1 Build matrix

| Directory | Binary (target) | Sources | Links | Build command |
|---|---|---|---|---|
| `cpp_trading_us` | `us_paper_trading` | main, fls_core, massive_rest, strategy, paper_trading, logger | curl, ssl, crypto, pthread | `cd cpp_trading_us && ./build.sh` |
| `cpp_trading_us_ib` | `us_ib_trading` | main, fls_core, massive_rest, strategy, logger, ib_client, ib_executor **+ all `third_party/ib_api/*.cpp`** | curl, ssl, crypto, pthread | `cd cpp_trading_us_ib && ./build.sh` |
| `cpp_trading` | `paper_trading` | main, fls_core, rest_client, ws_client, strategy, paper_trading, logger | curl, ssl, crypto, pthread | `cd cpp_trading && ./build.sh` |
| `cpp_trading_ah` | `ah_paper_trading` | same 7 as above | curl, ssl, crypto, pthread | `cd cpp_trading_ah && ./build.sh` |
| `cpp_trading_jp` | `jp_paper_trading` | main, fls_core, strategy_intra, strategy_cross, paper_trading, logger | pthread only | `cd cpp_trading_jp && ./build.sh` |
| `cpp_trading_topix` | `topix_paper_trading` | same 6 as JP | pthread only | `cd cpp_trading_topix && ./build.sh` |
| `cpp_trading_hk` | `hk_paper_trading` | same as JP/TOPIX | pthread only | `cd cpp_trading_hk && ./build.sh` |

All projects: **C++17**, CMake ≥ 3.16, `-O2 -Wall`. Each `build.sh` builds out-of-tree
in `/tmp/cpp_<name>_build`, then copies the binary back into the source directory.

```bash
cd "<ROOT>"
for d in cpp_trading_us cpp_trading_us_ib cpp_trading cpp_trading_ah \
         cpp_trading_jp cpp_trading_topix; do
  echo "=== $d ==="
  ( cd "$d" && ./build.sh ) || echo "FAILED: $d"
done
```

### 7.2 Engine-by-engine notes

#### `cpp_trading_us` (US paper engine)
- Files: `src/main.cpp` (poll loop, 21:30 gate), `massive_rest.cpp` (REST client),
  `strategy.cpp`/`fls_core.cpp` (FLS pair math), `paper_trading.cpp` (pnl CSV).
- **Not compiled:** `src/massive_ws.cpp` (WebSocket variant).
- Third-party `asio/`, `websocketpp/` are vendored but **unused**.
- Parameters (`main.cpp:60`): `StrategyEngine(0.0001, 2.0, 7, 3, 21)` →
  `(ebzu=1e-4, p_deta1=2.0, window=7, pairs/sector=3, zscore_window=21)`.
- Capital: **$400,000 per pair** (`strategy.cpp:31`), 15 sectors × 3 pairs ≈ $18M total.
- Runtime args: `./us_paper_trading [api_key] [log_dir] [warmup_dir]`
  (defaults: hardcoded Massive key, `logs`, `warmup_data`).
- Behaviour: loads `warmup_data/sectors.csv` (fatal if empty — this is the failure mode
  behind the 2026-09-28 missed session), warms up, then polls the **snapshot** endpoint
  every 30 s. Trade gate: local time 21:30–23:59; at midnight it books end-of-day PnL
  and stops trading (keeps collecting until the 04:05 stop).
- pnl file: `logs/pnl_<start-date>.csv`, one headerless row per midnight:
  `timestamp,trading_date,start_equity,end_equity,daily_pnl,daily_pct,open_positions`.
  **The process must be restarted daily** (cron does this); a process that survives
  multiple days appends multiple rows into the original day's file and the email
  notifier will report missing days.
- Logs: `logs/trading_YYYYMMDD.log`, `logs/launcher.log`, `logs/cron.log`.

#### `cpp_trading_us_ib` (IBKR paper execution)
- Additional requirement: the IB C++ API sources in `third_party/ib_api/` (69 files:
  `EClient.cpp`, `EClientSocket.cpp`, `EReader.cpp`, `DefaultEWrapper.cpp`, …).
  Copy the folder from the old machine or from the official IBKR TWS API archive.
- Capitals: `$200,000` per leg, `$400,000` per pair (`main.cpp:121`).
- Runtime args: `./us_ib_trading [api_key] [log_dir] [warmup_dir]`; `start.sh` passes
  `"" logs <warmup_dir>` (empty key ⇒ compiled default).
- Connects to `127.0.0.1:4002` (IB Gateway paper). If the connection fails it **continues
  in monitor-only mode** (no orders). Closes all positions at day change and on shutdown.
- No pnl CSV — it is an execution gateway; inspect `logs/trading_YYYYMMDD.log`.

#### `cpp_trading` (A-share)
- Data: TickFlow REST `https://api.tickflow.org` (`x-api-key` header).
- Warmup: no local files — fetches 2000×5m bars per sector at startup via
  `/v1/klines/batch`. 12 hardcoded sectors in `src/main.cpp`.
- Capital: 2,880,000 CNY per pair (`src/strategy.cpp:29`).
- `ws_client` compiles with raw OpenSSL; its subscribe send is a stub and the plan lacks
  WebSocket — REST polling (every ~15 s) is the effective feed.
- `ssl verify disabled` (`CURLOPT_SSL_VERIFYPEER=0`) — acceptable only on a trusted host.

#### `cpp_trading_ah` (A/H pairs)
- Warmup: `refresh_warmup.sh` → `export_warmup.py` (09:20 cron):
  - 12 A-share legs fetched from TickFlow (`count=2000`, 5m).
  - 12 H-share legs read from `../hk_mins_data/<CODE_with_dot_replaced_by_underscore>.csv`,
    column index 3 (`close`).
  - Writes `warmup_data/<SYMBOL>.csv` (A: `epoch_ms,close`; H: bare `close` per line)
    and `warmup_data/pairs.csv` (informational — the engine uses `main.cpp`'s pair list).
- Capital: 2,880,000 CNY per pair (`src/strategy.cpp:25`).
- Startup fails for a sector if either side has <100 bars.

#### `cpp_trading_jp` (NK225)
- Two processes: `price_bridge.py` (yfinance → `prices.csv`, 60 s) and
  `jp_paper_trading` (reads `prices.csv`).
- Warmup: `export_warmup.py` (at start) reads
  `<JOINED>/jquant/data/nk225_1min/<code>.csv`, aggregates to daily closes, 15 hardcoded
  sectors / 214 tickers, freshness ≤3 days (else exit 1). Outputs
  `warmup_data/sectors.csv`, `ticker_sector.csv`, `<code>.csv` (`YYYY-MM-DD,close`).
- Capital: 10,000,000 JPY per pair (`strategy_intra.cpp:18`, `strategy_cross.cpp:18`).
- Params: `StrategyEngine(0.0001, 1.5, 7, 3, 45)`.
- Runtime args: `./jp_paper_trading [log_dir] [warmup_dir] [price_file]`
  (defaults `logs warmup_data prices.csv`).
- `marketstack_rest.cpp` exists but is **not compiled** (dead code).

#### `cpp_trading_topix` (TOPIX ex-NK225)
- Same two-process design; `price_bridge.py` batches 200 tickers per yfinance call and
  keeps a `price_cache.json` for forward-fill.
- Warmup: `export_warmup.py` reads `…/topix_ex_nk225_1min/`, queries
  `https://api.jquants.com/v2/equities/master` for S33 sector classification, excludes
  NK225 names, drops tickers with <100 daily bars and sectors with <2 tickers →
  ~32 sectors / ~1,414 tickers. Hardcoded J-Quants key fallback at line 24
  (`JQUANTS_API_KEY` env var overrides).
- Capital: 2,000,000 JPY per pair (`strategy_intra.cpp:18`, `strategy_cross.cpp:18`).
- Requires `requests` (pip) in addition to yfinance.

#### `cpp_trading_hk` (disabled)
- Complete sibling engine (`hk_paper_trading`) but **its two cron lines are commented
  out**. Do not enable without a deliberate decision.

---

## 8. IB Gateway + IBC setup (US IB execution leg)

The IB leg needs a headless IB Gateway on `127.0.0.1:4002` (paper), automated login via
IBC, rendered by Xvfb. Verified versions: **IB Gateway 10.48**, **IBC 3.24.1**.

### 8.1 Install components

1. **IB Gateway 10.48** — install the offline installer to `/opt/ibgateway`
   (IBKR download page → *IB Gateway* → *Offline installer*). Run the installer as the
   cron user; ensure `/opt/ibgateway` is owned by that user.
2. **IBC 3.24.1** — download `IBCLinux-x64-3.24.1.zip` from github.com/IbcAlpha/IBC,
   unzip to `/opt/ibc`, then:
   ```bash
   chmod +x /opt/ibc/*.sh
   ```
3. **Xvfb** — `sudo apt install xvfb` (done in §2.2).

### 8.2 IB Gateway settings — `/opt/ibgateway/jts.ini`

```ini
[Logon]
s3store=true
Locale=en
displayedproxymsg=1
UseSSL=true
[IBGateway]
ApiOnly=true
TrustedIPs=127.0.0.1
```

(`ApiOnly=true` = headless mode; `TrustedIPs` allows local API clients without prompts.)

### 8.3 IBC settings — `/opt/ibc/config.ini` (key lines)

```ini
IbLoginId=caifengsteven1979
IbPassword=352471Cf
TradingMode=paper
ExistingSessionDetectedAction=primaryoverride
AcceptIncomingConnectionAction=accept
```

IBC's `gatewaystart.sh` reads this file; it automates the paper login. There is no 2FA
prompt for the paper account as configured.

### 8.4 How the start script works (`cpp_trading_us_ib/start_ibgateway.sh`)

1. `mkdir -p /tmp/ibgateway`; fix ownership of `/opt/ibgateway` via `sudo` if needed
   (**note: the sudo password is embedded in the script — replace it with a
   passwordless-sudo rule or remove it**).
2. Start `Xvfb :99 -screen 0 1024x768x24 -ac` (pid in `/tmp/ibgateway/xvfb.pid`).
3. Launch `bash /opt/ibc/gatewaystart.sh -inline` with `DISPLAY=:99`
   (pid in `/tmp/ibgateway/ibgateway.pid`, log `/tmp/ibgateway/ibgateway.log`).
4. Wait up to 120 s for TCP port **4002** to listen; exit 0 when it does.

Then `cpp_trading_us_ib/start.sh` waits 2 s and launches `us_ib_trading` (which connects
to `127.0.0.1:4002`, client id 1).

### 8.5 CRITICAL: create the logs directory first

The cron line redirects output to `cpp_trading_us_ib/logs/cron.log`. A shell resolves the
redirection **before** running the script, so if `logs/` does not exist the job dies
silently and the script never executes (its own `mkdir -p` never gets a chance). This
exact mistake kept the IB leg dead for months. During setup:

```bash
mkdir -p "<ROOT>/cpp_trading_us_ib/logs"
```

### 8.6 Validate the gateway (do this before relying on it)

Run it fully detached so your terminal/session cannot kill it:

```bash
cd "<ROOT>/cpp_trading_us_ib"
setsid bash -c 'bash start_ibgateway.sh > /tmp/opencode/ibgw_start.log 2>&1' </dev/null >/dev/null 2>&1 &
sleep 30
ss -tlnp | grep 4002                              # expect LISTEN on 4002
tail -5 /tmp/opencode/ibgw_start.log 2>/dev/null
tail -20 /tmp/ibgateway/logs/ibc-*.txt | grep -E "Login has completed|Setting Trading mode"
# socket-level probe:
timeout 5 bash -c 'exec 3<>/dev/tcp/127.0.0.1/4002 && echo TCP_OK'
```

Success criteria: `Login has completed`, `Trading mode = paper`, port 4002 listening,
TCP probe OK. Stop with `bash stop.sh` (which also stops the gateway and Xvfb).

---

## 9. Python environment & research scripts

### 9.1 Install packages

```bash
python3 -m pip install --user --break-system-packages \
  numpy pandas pyarrow scipy statsmodels matplotlib pymysql tushare akshare yfinance requests
```

(On Ubuntu 24.04 the system Python is "externally managed"; either use the flags above,
a virtualenv, or `pipx`. Cron invokes `/usr/bin/python3`, so user-site installs are the
simplest match to the original machine.)

### 9.2 Research entry points

| Script | Purpose | Data source | Output |
|---|---|---|---|
| `run_all.py` | Backtest the 4 historical Wind datasets | `fls_pair_data_*_5min/` | `python/results/full_analysis_*.png`, `all_results_comparison.csv` |
| `run_us.py` | US sector backtests | MySQL (`us_stock_sip_min_aggs`) | `python/results/us_*.png`, `us_results_YYYYMMDD.csv` |
| `run_ashare.py` | A-share sector backtests | `tickflow/a_share_1m_data/*.parquet` | `python/results/ashare_*.png`, `ashare_results_YYYYMMDD.csv` |
| `run_live.py` | Downloaded A-share daily run | akshare | `python/results/live_*.png/csv` |
| `run_explore.py` | All-sector sweep (13 CN + 15 US) | parquet + MySQL | `python/results/explore_*` |
| `download_a_daily.py` | A-share daily CSVs | Tushare | `a_daily_data/*.csv` |
| `download_hk_mins.py` | HK 5-min CSVs | Tushare (slow, rate-limited) | `hk_mins_data/*.csv` |
| `import_us_mins.py` | gz → MySQL | `*.csv.gz` | MySQL tables |
| `backtest_ah.py` | A/H 5-min backtest | Tushare (+`ah_cache.pkl`) | console |
| `backtest_ah_daily.py` | A/H daily backtest | Tushare (+`ah_daily_cache.pkl`) | console |
| `backtest_ah_full.py`, `backtest_ah_zscores.py` | A/H offline backtests | `a_daily_data/` + `hk_mins_data/` | console |
| `backtest_us_may7.py` | US replay from warmup CSVs | `cpp_trading_us/warmup_data` | console |
| `replay_us*.py`, `replay_china_detail.py` | Parse C++ trading logs into PnL | `cpp_trading*/logs/trading_*.log` | console |

`python/` package modules: `fls_core` (FLS solvers), `models` (pair selection +
cointegration), `strategy` (backtest loops), `improved_strategy` (stable/multi-pair),
`utils` (position simulation + stats), `data_loader` (CSV folder loader), `us_data`
(MySQL), `adata` (parquet), `live_data` (akshare/yfinance).

### 9.3 Sanity run

```bash
cd "<ROOT>"
python3 -c "import pandas, numpy, scipy, statsmodels, matplotlib, pymysql; print('deps OK')"
python3 backtest_ah_full.py        # offline, seconds, should print a report
python3 run_us.py                  # requires MySQL; prints per-sector results
```

---

## 10. Email notifiers

- Config: `scripts/email_config.py`
  - `GMAIL_USER` / `RECIPIENT`: `caifengsteven@gmail.com`
  - `GMAIL_APP_PASSWORD`: `lmbw odfr yhbq vzka` (Gmail app password, 2FA required)
  - SMTP: `smtp.gmail.com:587` + STARTTLS
  - `BASE_DIR`: `<ROOT>` — used to derive all engine paths
- `scripts/send_us_results.py` — runs **05:30 HKT Tue–Sat**, reports the **previous day's**
  US session. Reads `cpp_trading_us/logs/pnl_<date>.csv`, falls back to parsing
  `trading_<YYYYMMDD>.log`, sends `DATA MISSING` if neither exists. Baseline equity $18M.
- `scripts/send_japan_results.py` — runs **15:30 HKT Mon–Fri**, reports the **same day's**
  NK225 (baseline ¥900M) and TOPIX (baseline ¥282M) sessions in one email; a single
  missing engine is omitted, both missing → `DATA MISSING`.
- pnl CSV schema (both): headerless, 7 columns
  `timestamp,trading_date,start_equity,end_equity,daily_pnl,daily_pct,open_positions`.

Manual test:

```bash
cd "<ROOT>"
/usr/bin/python3 scripts/send_us_results.py  && tail -3 scripts/email_us.log
/usr/bin/python3 scripts/send_japan_results.py && tail -3 scripts/email_japan.log
```

Expected log lines: `… Results for trading date: YYYY-MM-DD` then
`Email sent: … (WIN ✅|LOSS ❌|DATA MISSING)`.

---

## 11. Cron installation

### 11.1 Install procedure (preserve any existing crontab)

```bash
crontab -l > /tmp/crontab.backup.$(date +%Y%m%d-%H%M%S).txt   # backup
cat > /tmp/fls_cron_block.txt <<'CRON'
<PASTE APPENDIX A, with <ROOT> replaced>
CRON
( crontab -l 2>/dev/null; cat /tmp/fls_cron_block.txt ) | crontab -
crontab -l | grep -c "FLS pair trading"    # expect the number of FLS lines
```

### 11.2 The US chained job (do not split it)

The US warmup export and engine start are **deliberately a single cron line**:

```
20 21 * * 1-5  cd ".../cpp_trading_us" && python3 export_warmup.py >> ".../logs/cron.log" 2>&1; /bin/bash ".../start.sh" >> ".../logs/cron.log" 2>&1
```

The engine must never start while `export_warmup.py` is rewriting `warmup_data/`.
A separate 21:25 start job caused the 2026-09-28 missed session (see §14.2).

### 11.3 Verify cron runs

```bash
journalctl -u cron --since "today" | grep -E "cpp_trading|send_.*results|daily_download"
```

---

## 12. Smoke tests & verification checklist

Run top to bottom on the new machine; each item has an expected result.

| # | Check | Command | Expected |
|---|---|---|---|
| 1 | TZ | `date` | `HKT` |
| 2 | C++ builds | §7.1 build loop | 6 binaries exist, exit 0 |
| 3 | Python deps | `python3 -c "import pandas,pymysql,yfinance,akshare,tushare;print('OK')"` | OK |
| 4 | MySQL | `python3 cpp_trading_us/daily_download.py 2026-10-21` | fetches 99 tickers or 429-retries then success |
| 5 | Warmup | §6.2 | `sectors.csv` = 15 lines, ~100 CSVs, no `.tmp` |
| 6 | Massive snapshot entitlement | curl from §4.2 | HTTP 200 (403 ⇒ engines cannot trade) |
| 7 | IB gateway | §8.6 | port 4002 LISTEN, "Login has completed" |
| 8 | Email | §10 manual runs | "Email sent" lines in logs |
| 9 | Cron | `crontab -l \| grep "FLS pair trading"` | all lines present (Appendix A) |
| 10 | Logs dirs exist | `for d in cpp_trading*; do test -d $d/logs \|\| echo "MISSING $d/logs"; done` | no output |
| 11 | Engine dry start (off-hours) | `cd cpp_trading_us && timeout 30 ./us_paper_trading` | "Loaded 15 sectors", "Phase 2", stop cleanly |
| 12 | A-share engine dry start | `cd cpp_trading && timeout 25 ./paper_trading` | warms up or logs API state (WS 403 expected) |

---

## 13. Daily operations runbook

**Health check (any time):**
```bash
cd "<ROOT>"
for d in cpp_trading_us cpp_trading_us_ib cpp_trading cpp_trading_ah cpp_trading_jp cpp_trading_topix; do
  echo "== $d"; [ -x "$d/status.sh" ] && bash "$d/status.sh" 2>/dev/null | head -4
done
ps -ef | grep -E "us_paper_trading|us_ib_trading|ah_paper_trading|jp_paper_trading|topix_paper_trading|paper_trading|price_bridge" | grep -v grep
ss -tlnp | grep 4002
```

**Key artifacts:**

| Artifact | Meaning |
|---|---|
| `logs/trading_YYYYMMDD.log` | per-session engine log (`[ts] [LEVEL] msg`) |
| `logs/pnl_YYYY-MM-DD.csv` | one row per completed session (written at midnight / stop) |
| `logs/launcher.log` | stdout of the engine (nohup) |
| `logs/cron.log` | start/stop/warmup cron output |
| `logs/archive/` | previous days' trading logs + pnl CSVs (moved at each start) |
| `warmup_data/sectors.csv` | sector universe the engine loads (fatal if empty) |
| `prices.csv` (JP/TOPIX) | yfinance bridge snapshot the engine reads |

**Manual operations:**
```bash
# US paper (outside session): stop, refresh warmup, start
bash cpp_trading_us/stop.sh
(cd cpp_trading_us && python3 export_warmup.py)
bash cpp_trading_us/start.sh

# IB leg
bash cpp_trading_us_ib/stop.sh
bash cpp_trading_us_ib/start.sh

# One-off results email
/usr/bin/python3 scripts/send_us_results.py
```

**Reading a silent US day:** check `Prices=x/99` in the trading log:
- `Prices=99/99`, `Open=0`, equity flat → strategy simply took no trades (possible on holidays).
- `Prices=0/99` for the whole session → **data feed failure** (Massive snapshot 403 / network). See §14.1.
- Engine log only 6 lines ending `No sectors loaded` → warmup failure. See §14.3.
- No `trading_YYYYMMDD.log` at all → start job never ran. See §14.4.

---

## 14. Troubleshooting & known failure classes

### 14.1 `$0.00` results with `Prices=0/99` (data entitlement)
**Symptom:** emails say `+$0.00 (WIN ✅)`; trading log shows `Prices=0/99 Changed=0` all
night; downloader log shows `HTTP 403` / `HTTP 429`.
**Cause:** the Massive plan does not include the **snapshot** endpoint
(`{"status":"NOT_AUTHORIZED","message":"You are not entitled to this data. Please upgrade
your plan"}`). Historical `/v2/aggs` may still work, which hides the problem from the
downloader.
**Diagnose:**
```bash
curl -s -o /dev/null -w "%{http_code}\n" \
 "https://api.massive.com/v2/snapshot/locale/us/markets/stocks/tickers?apiKey=<KEY>&tickers=AAPL"
tail -30 cpp_trading_us/logs/daily_download_cron.log | grep -E "HTTP 4|API failed"
```
**Fix:** upgrade the Massive plan / restore entitlement, or replace the engine's price
source. Until then every US session will be flat. (This was the cause 2026-10-08 →
2026-10-21.)

### 14.2 Engine dies seconds after start — "No sectors loaded"
**Symptom:** `trading_YYYYMMDD.log` has ~6 lines ending
`ERROR: No sectors loaded from warmup_data/sectors.csv`; no pnl; email says DATA MISSING.
**Cause:** historical race — `start.sh` ran while `export_warmup.py` was still rewriting
`warmup_data/` (truncating `sectors.csv` under the engine). Occurred 2026-09-28.
**Status:** fixed 2026-10-01 by (a) chaining export→start in one cron job, (b) writing
`sectors.csv` first and atomically, (c) atomic per-ticker writes.
**If it recurs:** check that the crontab still has the **single chained** line
(Appendix A) — do not reintroduce a separate 21:25 start.

### 14.3 Warmup export crashes / empty sectors.csv
**Symptom:** `OSError: Cannot save file into a non-existent directory: …/warmup_data` or
`No sectors loaded`; possibly `BlockingIOError [Errno 11]` / `Too many open files`.
**Cause:** NAS/mount hiccup or file-descriptor exhaustion (observed Aug 2026); or MySQL
unreachable.
**Fix:** ensure the mount is healthy, raise `ulimit -n`, re-run
`python3 cpp_trading_us/export_warmup.py`, verify `sectors.csv` (15 lines) and no
`.tmp` leftovers.

### 14.4 A scheduled job produced no output at all
**Symptom:** cron.log has no line for the job; engine never started; no error anywhere.
**Cause:** the shell could not open the redirect target (missing `logs/` directory, or
the mount was unavailable at that instant). Redirection is resolved **before** the script
runs. Also seen when a whole start/stop line was accidentally removed from the crontab.
**Diagnose:**
```bash
crontab -l | grep -- "<the job>"
journalctl -u cron --since "-2 days" | grep -F "<script>"
for d in cpp_trading*; do test -d "$d/logs" || echo "MISSING $d/logs"; done
```
**Fix:** `mkdir -p <dir>/logs` for every engine, verify the crontab line, and re-run the
script manually to confirm.

### 14.5 Runaway engine / several days of results missing
**Symptom:** one `trading_YYYYMMDD.log` spans multiple days; one `pnl_*.csv` contains
several rows with different trading dates; the email notifier reports gaps.
**Cause:** a stop job failed (mount/cron hiccup), the process survived, and because
`paper_trading.cpp` keeps the same open file handle, later days' rows are appended to the
first day's file.
**Fix:** `bash <dir>/stop.sh`, then start normally. Prevention: the next day's `start.sh`
kills stale PIDs, but if it cannot run you get a runaway — monitor that the 04:05 stop
logs `Stopped (PID …)`.

### 14.6 IB leg never starts
**Symptom:** no files in `cpp_trading_us_ib/logs/`.
**Cause:** missing `logs/` directory → cron redirect fails before the script runs
(§8.5). Historically also simply missing because it was never created.
**Fix:** `mkdir -p cpp_trading_us_ib/logs`; then validate the gateway manually (§8.6).

### 14.7 Machine reboot / downtime
Sessions that fall inside downtime are simply lost (no backfill of trading). After boot,
`@reboot` cron entries and the regular schedule resume. Monitor uptime; consider an
alert on missed `Started (PID …)` lines.

### 14.8 Holidays
There is **no holiday calendar** anywhere. On US market holidays the engine still runs,
sees prices, takes no trades, and reports `$0.00` — that is normal. Only treat `$0.00`
as a failure when `Prices=0/99` (see §14.1).

### 14.9 Email script tracebacks
Open `scripts/email_us.log` / `email_japan.log`. Common causes: missing pnl/log files
(DATA MISSING path handles it), SMTP auth failure (re-issue the Gmail **app** password),
`BlockingIOError`/`Errno 24` (NAS or fd limits), wrong host timezone (date off by one).

---

## 15. Disaster recovery — what to copy from the old machine

Priority order:

1. **Entire `<ROOT>`** (code + data), excluding build outputs:
   ```bash
   rsync -a --exclude='build/' --exclude='__pycache__' --exclude='*.pid' \
     "<old>/FLS pair trading/" "<new>/FLS pair trading/"
   ```
2. **MySQL dump** of `us_stock_sip_min_aggs` (§6.1 Option A).
3. **External data stores**: `<JOINED>/jquant/data/` and
   `/mnt/nas/data4/github project/tickflow/a_share_1m_data/`.
4. **IB config**: `/opt/ibgateway/jts.ini`, `/opt/ibc/config.ini` (or reinstall §8).
5. **Crontab**: `crontab -l > crontab.old.txt` (compare against Appendix A).
6. **Logs** (optional, for history): each engine's `logs/` + `logs/archive/`, and
   `scripts/email_*.log`.

Then rebuild all binaries (§7) and run the checklist (§12).

---

## 16. Using this guide with an AI coding agent

If another AI assistant is performing the rebuild:

1. Give it this file and the `<ROOT>` copy. Tell it the **target absolute path** first.
2. Require it to run §5.3 (path rewrite verification) and §12 (checklist) before declaring
   success, pasting command output as evidence.
3. Prohibit "improving" the cron structure: the single chained US job and atomic warmup
   writes are load-bearing bug fixes (§14.2).
4. Require it to verify the Massive **snapshot** endpoint returns 200 before claiming the
   US system is functional (a 403 still yields a "running" engine that never trades).
5. Require the IB gateway validation (§8.6) with pasted evidence (`ss`, IBC log, TCP probe).
6. Never let it overwrite the whole crontab — append the block (Appendix A).
7. After the rebuild, rotate all credentials (§4.1) and update every occurrence.

---

## Appendix A — exact cron block (FSL only)

Replace `<ROOT>` with the absolute path on the target machine. Copy verbatim otherwise.

```cron
# ===== FLS Pair Trading =====
# US daily data download: prior US session -> MySQL (Tue-Sat 07:00 HKT)
0 7 * * 2-6 cd "<ROOT>/cpp_trading_us" && /usr/bin/python3 daily_download.py >> "<ROOT>/cpp_trading_us/logs/daily_download_cron.log" 2>&1
# US paper trading: warmup export THEN engine start (single chained job — do not split)
20 21 * * 1-5 cd "<ROOT>/cpp_trading_us" && python3 export_warmup.py >> "<ROOT>/cpp_trading_us/logs/cron.log" 2>&1; /bin/bash "<ROOT>/cpp_trading_us/start.sh" >> "<ROOT>/cpp_trading_us/logs/cron.log" 2>&1
# US paper trading stop (crosses midnight)
5 4 * * 2-6 /bin/bash "<ROOT>/cpp_trading_us/stop.sh" >> "<ROOT>/cpp_trading_us/logs/cron.log" 2>&1
# US IB execution gateway start/stop (paper IBKR via IB Gateway :4002)
25 21 * * 1-5 /bin/bash "<ROOT>/cpp_trading_us_ib/start.sh" >> "<ROOT>/cpp_trading_us_ib/logs/cron.log" 2>&1
5 4 * * 2-6 /bin/bash "<ROOT>/cpp_trading_us_ib/stop.sh" >> "<ROOT>/cpp_trading_us_ib/logs/cron.log" 2>&1
# A-share paper trading (09:25-15:05 HKT)
25 9 * * 1-5 /bin/bash "<ROOT>/cpp_trading/start.sh" >> "<ROOT>/cpp_trading/logs/cron.log" 2>&1
5 15 * * 1-5 /bin/bash "<ROOT>/cpp_trading/stop.sh" >> "<ROOT>/cpp_trading/logs/cron.log" 2>&1
# A/H paper trading (warmup 09:20, start 09:26, stop 15:05 HKT)
20 9 * * 1-5 /bin/bash "<ROOT>/cpp_trading_ah/refresh_warmup.sh" >> "<ROOT>/cpp_trading_ah/logs/cron.log" 2>&1
26 9 * * 1-5 /bin/bash "<ROOT>/cpp_trading_ah/start.sh" >> "<ROOT>/cpp_trading_ah/logs/cron.log" 2>&1
5 15 * * 1-5 /bin/bash "<ROOT>/cpp_trading_ah/stop.sh" >> "<ROOT>/cpp_trading_ah/logs/cron.log" 2>&1
# Japan NK225 + TOPIX paper trading (07:55-14:35 HKT)
55 7 * * 1-5 /bin/bash "<ROOT>/cpp_trading_jp/start.sh" >> "<ROOT>/cpp_trading_jp/logs/cron.log" 2>&1
55 7 * * 1-5 /bin/bash "<ROOT>/cpp_trading_topix/start.sh" >> "<ROOT>/cpp_trading_topix/logs/cron.log" 2>&1
35 14 * * 1-5 /bin/bash "<ROOT>/cpp_trading_jp/stop.sh" >> "<ROOT>/cpp_trading_jp/logs/cron.log" 2>&1
35 14 * * 1-5 /bin/bash "<ROOT>/cpp_trading_topix/stop.sh" >> "<ROOT>/cpp_trading_topix/logs/cron.log" 2>&1
# HK cross-sector paper trading — DISABLED
# DISABLED 30 9 * * 1-5 /bin/bash "<ROOT>/cpp_trading_hk/start.sh" >> "<ROOT>/cpp_trading_hk/logs/cron.log" 2>&1
# DISABLED 5 16 * * 1-5 /bin/bash "<ROOT>/cpp_trading_hk/stop.sh" >> "<ROOT>/cpp_trading_hk/logs/cron.log" 2>&1
# Results emails
30 5 * * 2-6 /usr/bin/python3 "<ROOT>/scripts/send_us_results.py" >> "<ROOT>/scripts/email_us.log" 2>&1
30 15 * * 1-5 /usr/bin/python3 "<ROOT>/scripts/send_japan_results.py" >> "<ROOT>/scripts/email_japan.log" 2>&1
```

---

## Appendix B — engine parameters & artifacts

| Engine | Strategy ctor params | Capital / pair | Warmup dir | Runtime args | pnl file |
|---|---|---|---|---|---|
| `us_paper_trading` | `(0.0001, 2.0, 7, 3, 21)` | $400,000 | `warmup_data` | `[key] [logs] [warmup]` | `logs/pnl_<date>.csv` |
| `us_ib_trading` | `(0.0001, 2.0, 7, 3, 21)` | $200k/leg, $400k/pair | `warmup_data` (shared US) | `[key] [logs] [warmup]` | none (execution only) |
| `paper_trading` (A) | `(0.0001, 2.0, 7, 3)` | ¥/CNY 2,880,000 | none (live klines) | `[key] [logs]` | `logs/pnl_<date>.csv` |
| `ah_paper_trading` | `(0.0001, 2.0, 7)` | CNY 2,880,000 | `warmup_data` | `[key] [logs]` | `logs/pnl_<date>.csv` |
| `jp_paper_trading` | `(0.0001, 1.5, 7, 3, 45)` | ¥10,000,000 | `warmup_data` | `[logs] [warmup] [prices]` | `logs/pnl_<date>.csv` |
| `topix_paper_trading` | `(0.0001, 1.5, 7, 3, 45)` | ¥2,000,000 | `warmup_data` | `[logs] [warmup] [prices]` | `logs/pnl_<date>.csv` |

Naming conventions:
- trading log: `trading_YYYYMMDD.log`
- pnl: `pnl_YYYY-MM-DD.csv` (headerless, 7 columns:
  `timestamp,trading_date,start_equity,end_equity,daily_pnl,daily_pct,open_positions`)
- pid: `logs/<binary>.pid`; archive: `logs/archive/`
- prices bridge (JP/TOPIX): `prices.csv` (`ticker,price`, header `timestamp,<ISO ts>`)

---

## Appendix C — change log of applied fixes

| Date | Change | Reason |
|---|---|---|
| 2026-10-01 | `cpp_trading_us/export_warmup.py`: write `sectors.csv` **first** + atomic temp→`os.replace`; every ticker CSV also written atomically | Missed session 2026-09-28: engine read a truncated `sectors.csv` while the export was rewriting it |
| 2026-10-01 | Crontab: replaced separate `20 21` export + `25 21` start with **one chained** job `export && start` | Same race; engine must never start mid-export |
| 2026-10-01 | Created `cpp_trading_us_ib/logs/` | Cron redirect failed (missing dir) → IB leg never ran |
| 2026-10-01 | Validated IB Gateway boot (Xvfb + IBC paper login, port 4002) | First successful end-to-end IB validation |

---

*End of document. Keep this file versioned with the project and re-verify §12 after every
major change (OS upgrade, package upgrade, plan/API change).*
