# Ingestion — IEX DEEP → per-ticker parquet

Stage 1 of the unified pipeline. Downloads IEX DEEP pcap files, parses them into
book-update / trade CSVs, and converts them into per-ticker parquet files for
the downstream research and strategy stages.

## What this stage produces

For each ticker in `final_tickers.csv`:

| File | Contents |
|---|---|
| `parquet_files/<TICKER>_trades.parquet` | tick-by-tick trade prints (`packet_timestamp`, `message_timestamp`, `symbol`, `price`, `size`) |
| `parquet_files/<TICKER>_book_updates.parquet` | top-of-book / depth snapshots (`packet_timestamp`, `message_timestamp`, `symbol`, `BID_*`, `ASK_*`) |

`SPY.parquet` is also included as a pre-built sample used by the research stage's
default config.

A small companion CSV, `sentiment_summary.csv`, holds Finnhub-derived daily
sentiment aggregates produced by `parquet_maker.py` (cached in
`sentiment_cache.csv`).

## Layout

```
ingestion/
├── Vagrantfile                # Ubuntu VM with tcpdump + pypy3 for the parser
├── run_pipeline.py            # download → parse → parquet driver
├── parquet_maker.py           # standalone parquet builder + Finnhub sentiment
├── get_tickers.py             # builds final_tickers.csv
├── inspect_data.py            # quick parquet sanity-check
├── final_tickers.csv          # tickers to ingest (S&P 500 subset)
├── ticker_universe.csv        # full candidate universe
├── parquet_files/             # output: one *_trades.parquet + *_book_updates.parquet per ticker
├── sentiment_cache.csv        # Finnhub raw responses (caching)
├── sentiment_summary.csv      # daily-aggregated sentiment per ticker
└── iexdownloaderparser/       # vendored IEX parser (clone of shared_code/iexdownloaderparser)
```

## Why a Vagrant VM?

The IEX parser needs `tcpdump` and works best on a Linux-y filesystem with
PyPy for speed. The included `Vagrantfile` provisions an Ubuntu box with the
right tools, mounts the project root at `/vagrant`, and lets you run the
pipeline inside the VM regardless of host OS.

If you already have `tcpdump`, `gunzip`, and Python 3 on a Linux/macOS host
you can skip Vagrant and run `run_pipeline.py` directly.

## Quick start

### Option A — Inside the Vagrant VM (recommended)

```bash
# from this directory, on the host
vagrant up
vagrant ssh

# inside the VM
cd /vagrant
python3 run_pipeline.py \
    --ticker-csv final_tickers.csv \
    --start-date 2022-08-01 \
    --end-date   2022-08-01
```

### Option B — Direct (Linux/macOS host with tcpdump installed)

```bash
python run_pipeline.py \
    --ticker-csv final_tickers.csv \
    --start-date 2022-08-01 \
    --end-date   2022-08-01
```

### Useful flags

| Flag | What it does |
|---|---|
| `--tickers SPY,AAPL,...` | inline tickers instead of `--ticker-csv` |
| `--skip-download` | re-use already-downloaded pcaps |
| `--skip-parse` | re-use already-parsed CSVs (only re-build parquet) |
| `--overwrite` | replace existing parquet files |
| `--download-dir`, `--snapshots-dir`, `--parquet-dir` | override defaults |

## Sentiment (optional)

`parquet_maker.py` enriches the dataset with daily sentiment scores pulled from
Finnhub. Set `FINNHUB_API_KEY` in your environment, then:

```bash
python parquet_maker.py
```

The script caches raw responses in `sentiment_cache.csv` so re-runs are cheap.

## Inspecting a parquet

```bash
python inspect_data.py parquet_files/AAPL_trades.parquet
```

## Pipeline integration

This stage is invoked by the top-level orchestrator
([`pipeline/run_pipeline.py`](../pipeline/run_pipeline.py)) as Stage 1. Pass
`--skip-ingestion` (or `--demo`) at the top level to re-use the parquet files
already in `parquet_files/`.

## Required env vars

```env
FINNHUB_API_KEY=...        # only if you run parquet_maker.py / sentiment
```

No keys are needed for the pcap → parquet path itself — IEX historical pcaps
are public.
