# Data directory

Every `*.csv` in this directory is a dataset; the filename (without `.csv`)
is the dataset name you reference in `config.yaml`.

## CSV format

One row per bar. Only a timestamp and a close price are strictly required —
the loader is forgiving:

- **timestamp column**: named `date`, `datetime`, `timestamp`, `time` (any
  case), or the first column; ISO strings (`2024-01-31`, `2024-01-31 14:00:00`)
  or unix epoch seconds/milliseconds.
- **price columns**: `open`, `high`, `low`, `close`, `volume` (any case).
  Missing open/high/low are synthesized from close; missing volume becomes 0.
- Rows are sorted and de-duplicated automatically; timezones are normalized
  to naive UTC.

## Bundled sample data

`sample_trend_daily.csv` and `sample_meanrev_daily.csv` are **synthetic**
(seeded random walks — one trending, one mean-reverting), bundled so the
platform works out of the box. They are good for trying the workflow and
smoke-testing strategies, not for drawing real conclusions. Regenerate them
with `python scripts/generate_sample_data.py`.

## Getting real data

```bash
# Daily US equities / ETFs / indices from stooq (no key needed)
python scripts/fetch_data.py stooq spy.us

# Crypto from Binance public API (no key needed)
python scripts/fetch_data.py binance BTCUSDT --interval 1d --start 2018-01-01

# Anything Yahoo Finance has (pip install yfinance first)
python scripts/fetch_data.py yfinance BTC-USD --start 2017-01-01
```

Or export a CSV from TradingView / your broker and drop it here — the loader
will almost certainly read it as-is.
