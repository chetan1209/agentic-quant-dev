"""
run_pipeline.py
───────────────
End-to-end pipeline:
  1. Download IEX DEEP pcap files for a date range
  2. Parse each pcap with parse_iex_pcap.py (via gunzip | tcpdump | python)
  3. Convert the resulting book_snapshots CSVs into per-ticker parquet files

Directory structure expected:
  your_working_directory/        ← run this script from here
  ├── Vagrantfile
  ├── run_pipeline.py
  ├── my_tickers.csv
  ├── parquet_files/
  └── iexdownloaderparser/
      ├── src/
      │   ├── parse_iex_pcap.py
      │   ├── download_iex_pcaps.py
      │   └── stockbook.py
      └── data/
          ├── iex_downloads/
          └── book_snapshots/

Inside the VM (after moving Vagrantfile), everything above is mounted at /vagrant.

Run from inside the VM:
  cd /vagrant
  python3 run_pipeline.py --ticker-csv final_tickers.csv --start-date 2022-08-01 --end-date 2022-08-01
"""

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


# ── constants ─────────────────────────────────────────────────────────────────

# Root of the iexdownloaderparser repo, relative to this script.
# The parser subprocess runs with this as its cwd so that:
#   - stockbook.py is importable (it lives in src/ but parse_iex_pcap.py
#     does a bare "from stockbook import StockBook")
#   - output files land in data/book_snapshots/ and data/text_tick_data/
#     relative to the repo root, not relative to this script
REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "iexdownloaderparser")


# ── helpers ───────────────────────────────────────────────────────────────────

def log(msg: str) -> None:
    print(f"[pipeline] {msg}", flush=True)


def load_tickers(csv_path: str) -> list:
    """Read a single-column CSV of tickers and return a list of symbols."""
    df = pd.read_csv(csv_path, header=None)
    tickers = (
        df.iloc[:, 0]
        .dropna()
        .str.strip()
        .str.upper()
        .tolist()
    )
    if not tickers:
        raise ValueError(f"No tickers found in {csv_path}")
    log(f"Loaded {len(tickers)} tickers from {csv_path}: {tickers}")
    return tickers


def find_python_interpreter() -> str:
    """Mirror the logic in parse_all.sh: prefer pypy if available."""
    for interp in ("/var/lib/snapd/snap/bin/pypy3",
                   "/usr/bin/pypy3.7",
                   "/usr/bin/python3"):
        if Path(interp).exists():
            return interp
    return "python3"


# ── step 1: download ──────────────────────────────────────────────────────────

def download(start_date: str, end_date: str, download_dir: str) -> None:
    log(f"Downloading IEX DEEP pcaps from {start_date} to {end_date} → {download_dir}")
    cmd = [
        sys.executable,
        os.path.join(REPO_DIR, "src", "download_iex_pcaps.py"),
        "--start-date",   start_date,
        "--end-date",     end_date,
        "--download-dir", download_dir,
    ]
    subprocess.run(cmd, check=True)
    log("Download complete.")


# ── step 2: parse ─────────────────────────────────────────────────────────────

def parse_pcaps(tickers_str: str, download_dir: str) -> None:
    """
    For every .pcap.gz in <download_dir>/DEEP/ run:
      gunzip -d -c <file> | tcpdump -r - -w - -s 0 \
        | <python> src/parse_iex_pcap.py /dev/stdin \
              --symbols <tickers> \
              --trade-date <YYYYMMDD> \
              --output-deep-books-too

    The subprocess cwd is set to REPO_DIR so that:
      - stockbook.py is importable by parse_iex_pcap.py
      - output CSVs land in iexdownloaderparser/data/book_snapshots/
    """
    pcap_files = sorted(glob.glob(os.path.join(download_dir, "DEEP", "*.gz")))
    if not pcap_files:
        log(f"WARNING: no pcap files found in {download_dir}/DEEP/")
        return

    python_interp = find_python_interpreter()
    log(f"Using interpreter: {python_interp}")

    for pcap in pcap_files:
        basename = os.path.basename(pcap)
        parts = basename.split("_")
        try:
            pcap_date = parts[2]
            int(pcap_date)  # sanity check it looks like a date
        except (IndexError, ValueError):
            log(f"WARNING: could not extract date from {basename}, skipping.")
            continue

        log(f"Parsing {basename}  (date={pcap_date}, symbols={tickers_str})")

        # Use absolute path to the pcap so it's correct regardless of cwd
        abs_pcap = os.path.abspath(pcap)

        gunzip  = subprocess.Popen(
            ["gunzip", "-d", "-c", abs_pcap],
            stdout=subprocess.PIPE,
        )
        tcpdump = subprocess.Popen(
            ["tcpdump", "-r", "-", "-w", "-", "-s", "0"],
            stdin=gunzip.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,  # suppress tcpdump's progress noise
        )
        parser  = subprocess.Popen(
            [
                python_interp, "src/parse_iex_pcap.py", "/dev/stdin",
                "--symbols",    tickers_str,
                "--trade-date", pcap_date,
                "--output-deep-books-too",
            ],
            stdin=tcpdump.stdout,
            cwd=REPO_DIR,   # critical: sets working dir so stockbook imports
                            # correctly and output files land in the right place
        )

        # Let gunzip/tcpdump receive SIGPIPE if parser exits early
        gunzip.stdout.close()
        tcpdump.stdout.close()

        parser.wait()
        tcpdump.wait()
        gunzip.wait()

        if parser.returncode not in (0, None):
            log(f"WARNING: parser exited with code {parser.returncode} for {basename}")

    log("Parsing complete.")


# ── step 3: csv → parquet ─────────────────────────────────────────────────────

# Columns that are always renamed the same way regardless of file type
BASE_COLUMN_MAP = {
    "COLLECTION_TIME": "packet_timestamp",
    "MESSAGE_ID":      "message_timestamp",
    "SYMBOL":          "symbol",
}

# Extra renames specific to trades files
TRADES_COLUMN_MAP = {
    **BASE_COLUMN_MAP,
    "PRICE": "price",
    "SIZE":  "size",
}


def _file_type(path: str):
    """Return 'trades', 'book_updates', or None based on filename."""
    if "trades" in path:
        return "trades"
    if "book_updates" in path:
        return "book_updates"
    return None


def process_csv(file_path: str, file_type: str) -> pd.DataFrame:
    """
    Read a CSV and return a cleaned DataFrame.

    For trades: rename the known fixed columns.
    For book_updates: rename the fixed base columns and keep ALL BID_*/ASK_*
    columns as-is, so this works regardless of how many price levels the
    parser was configured with.
    """
    log(f"  Reading {os.path.basename(file_path)} ...")
    df = pd.read_csv(file_path)

    if file_type == "trades":
        cols_to_rename = {k: v for k, v in TRADES_COLUMN_MAP.items() if k in df.columns}
        cols_to_keep   = list(cols_to_rename.keys())
        df = df[cols_to_keep].rename(columns=cols_to_rename)

    elif file_type == "book_updates":
        cols_to_rename   = {k: v for k, v in BASE_COLUMN_MAP.items() if k in df.columns}
        price_level_cols = [c for c in df.columns if c.startswith("BID_") or c.startswith("ASK_")]
        cols_to_keep     = list(cols_to_rename.keys()) + price_level_cols
        df = df[cols_to_keep].rename(columns=cols_to_rename)

    return df


def build_parquets(
    tickers: list,
    snapshots_dir: str,
    parquet_dir: str,
    overwrite: bool,
) -> None:
    os.makedirs(parquet_dir, exist_ok=True)

    ticker_set = set(tickers)
    csv_files  = sorted(glob.glob(os.path.join(snapshots_dir, "*.csv.gz")))

    if not csv_files:
        log(f"WARNING: no CSV files found in {snapshots_dir}")
        return

    # Accumulate frames per (ticker, file_type) so multiple CSVs
    # (e.g. multiple dates) get merged into one parquet per ticker
    ticker_frames: dict = {t: {"trades": [], "book_updates": []} for t in tickers}

    for csv_file in csv_files:
        ftype = _file_type(csv_file)
        if ftype is None:
            log(f"Skipping unrecognized CSV: {csv_file}")
            continue

        df = process_csv(csv_file, ftype)

        if "symbol" not in df.columns:
            log(f"  No 'symbol' column after mapping — skipping.")
            continue

        for sym, group in df.groupby("symbol"):
            if sym in ticker_set:
                ticker_frames[sym][ftype].append(group)

    for ticker in tickers:
        for ftype in ("trades", "book_updates"):
            frames   = ticker_frames[ticker][ftype]
            out_path = os.path.join(parquet_dir, f"{ticker}_{ftype}.parquet")

            if not frames:
                log(f"  No {ftype} data found for {ticker} — skipping.")
                continue

            if os.path.exists(out_path) and not overwrite:
                log(f"  {out_path} already exists — skipping (use --overwrite to replace).")
                continue

            combined = pd.concat(frames, ignore_index=True)
            combined.to_parquet(out_path, index=False, engine="fastparquet")
            log(f"  → {out_path}  ({len(combined):,} rows)")

    log("Parquet generation complete.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Download → parse → parquet pipeline for IEX DEEP data."
    )

    ticker_group = p.add_mutually_exclusive_group(required=True)
    ticker_group.add_argument(
        "--tickers",
        help="Comma-separated ticker symbols, e.g. SPY,AAPL,MSFT",
    )
    ticker_group.add_argument(
        "--ticker-csv",
        help="Path to a single-column CSV file of ticker symbols",
    )

    p.add_argument("--start-date",    required=True,  help="Start date YYYY-MM-DD")
    p.add_argument("--end-date",      required=True,  help="End date   YYYY-MM-DD")
    p.add_argument("--download-dir",
                   default=os.path.join(REPO_DIR, "data", "iex_downloads"),
                   help="Where pcaps are downloaded (default: iexdownloaderparser/data/iex_downloads)")
    p.add_argument("--snapshots-dir",
                   default=os.path.join(REPO_DIR, "data", "book_snapshots"),
                   help="Where parsed CSVs live (default: iexdownloaderparser/data/book_snapshots)")
    p.add_argument("--parquet-dir",
                   default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "parquet_files"),
                   help="Where parquet files are written (default: parquet_files/ next to this script)")
    p.add_argument("--skip-download", action="store_true",
                   help="Skip download step — re-use already-downloaded pcaps")
    p.add_argument("--skip-parse",    action="store_true",
                   help="Skip parse step — re-use already-parsed CSVs")
    p.add_argument("--overwrite",     action="store_true",
                   help="Overwrite existing parquet files (default: skip existing)")
    return p.parse_args()


def main():
    args = parse_args()

    if args.ticker_csv:
        tickers_list = load_tickers(args.ticker_csv)
    else:
        tickers_list = [t.strip().upper() for t in args.tickers.split(",")]

    tickers_str = ",".join(tickers_list)

    log(f"Tickers      : {tickers_list}")
    log(f"Date range   : {args.start_date} → {args.end_date}")
    log(f"Repo dir     : {REPO_DIR}")
    log(f"Download dir : {args.download_dir}")
    log(f"Snapshots dir: {args.snapshots_dir}")
    log(f"Parquet dir  : {args.parquet_dir}")

    if args.skip_download:
        log("Skipping download step.")
    else:
        download(args.start_date, args.end_date, args.download_dir)

    if args.skip_parse:
        log("Skipping parse step.")
    else:
        parse_pcaps(tickers_str, args.download_dir)

    build_parquets(
        tickers       = tickers_list,
        snapshots_dir = args.snapshots_dir,
        parquet_dir   = args.parquet_dir,
        overwrite     = args.overwrite,
    )

    log("Pipeline finished.")


if __name__ == "__main__":
    main()