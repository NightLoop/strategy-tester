#!/usr/bin/env python3
"""Fetch real market data into data/ as strategy-tester-ready CSVs.

Sources (no API key needed):

  stooq     Daily stocks/ETFs/indices/FX, e.g. spy.us, aapl.us, ^spx, btcusd
            python scripts/fetch_data.py stooq spy.us
  binance   Crypto spot klines, e.g. BTCUSDT with --interval 1d/4h/1h
            python scripts/fetch_data.py binance BTCUSDT --interval 1d --start 2018-01-01
  yfinance  Anything Yahoo Finance has (requires: pip install yfinance)
            python scripts/fetch_data.py yfinance BTC-USD --start 2017-01-01

The output filename becomes the dataset name, e.g. data/spy_us_daily.csv ->
dataset "spy_us_daily" in config.yaml.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _http_get(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "strategy-tester/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _slug(symbol: str, suffix: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", symbol.lower()).strip("_") + f"_{suffix}"


def fetch_stooq(symbol: str, out: Path) -> Path:
    url = f"https://stooq.com/q/d/l/?s={urllib.parse.quote(symbol)}&i=d"
    body = _http_get(url).decode("utf-8", "replace")
    if not body.startswith("Date,") or len(body.splitlines()) < 10:
        raise SystemExit(f"stooq returned no data for {symbol!r}: {body[:200]}")
    path = out / f"{_slug(symbol, 'daily')}.csv"
    path.write_text(body)
    return path


def fetch_binance(symbol: str, interval: str, start: str, out: Path) -> Path:
    """Page through /api/v3/klines (1000 bars per request)."""
    base = "https://api.binance.com/api/v3/klines"
    start_ms = int(dt.datetime.fromisoformat(start).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
    rows: list[str] = ["date,open,high,low,close,volume"]
    while True:
        q = urllib.parse.urlencode(
            {"symbol": symbol.upper(), "interval": interval, "startTime": start_ms, "limit": 1000}
        )
        batch = json.loads(_http_get(f"{base}?{q}"))
        if not isinstance(batch, list):
            raise SystemExit(f"binance error for {symbol!r}: {batch}")
        if not batch:
            break
        for k in batch:
            ts = dt.datetime.fromtimestamp(k[0] / 1000, tz=dt.timezone.utc)
            rows.append(f"{ts.strftime('%Y-%m-%d %H:%M:%S')},{k[1]},{k[2]},{k[3]},{k[4]},{k[5]}")
        start_ms = batch[-1][0] + 1
        if len(batch) < 1000:
            break
        time.sleep(0.25)  # stay well under rate limits
    if len(rows) < 10:
        raise SystemExit(f"binance returned too little data for {symbol!r}")
    path = out / f"{_slug(symbol, interval)}.csv"
    path.write_text("\n".join(rows) + "\n")
    return path


def fetch_yfinance(symbol: str, start: str, interval: str, out: Path) -> Path:
    try:
        import yfinance as yf
    except ImportError:
        raise SystemExit("yfinance is not installed — run: pip install yfinance")
    df = yf.download(symbol, start=start, interval=interval, auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise SystemExit(f"yfinance returned no data for {symbol!r}")
    if hasattr(df.columns, "nlevels") and df.columns.nlevels > 1:
        df.columns = [c[0] for c in df.columns]  # flatten (field, ticker) columns
    df = df.reset_index()
    suffix = "daily" if interval == "1d" else interval
    path = out / f"{_slug(symbol, suffix)}.csv"
    df.to_csv(path, index=False)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["stooq", "binance", "yfinance"])
    ap.add_argument("symbol")
    ap.add_argument("--interval", default="1d", help="binance/yfinance bar interval (default 1d)")
    ap.add_argument("--start", default="2015-01-01", help="history start date (default 2015-01-01)")
    ap.add_argument("--out", default=str(DATA_DIR), help="output directory (default: data/)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.source == "stooq":
        path = fetch_stooq(args.symbol, out)
    elif args.source == "binance":
        path = fetch_binance(args.symbol, args.interval, args.start, out)
    else:
        path = fetch_yfinance(args.symbol, args.start, args.interval, out)
    n = sum(1 for _ in open(path)) - 1
    print(f"wrote {path} ({n} bars) — dataset name: {path.stem}")


if __name__ == "__main__":
    main()
