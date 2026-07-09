"""Data loading and normalization.

Datasets are CSV files living in one or more data directories. Adding a new
dataset means dropping a CSV in ``data/`` — the loader figures out the rest:

* the timestamp column is auto-detected (``date``/``time``/``datetime``/
  ``timestamp``, case-insensitive, ISO strings or unix epoch seconds/ms),
* OHLCV columns are matched case-insensitively,
* rows are sorted, duplicate timestamps dropped (last wins), rows without a
  close price dropped,
* missing open/high/low columns are synthesized from close (with a warning),
  missing volume becomes 0.

The canonical frame has a tz-naive UTC ``DatetimeIndex`` and float columns
``open, high, low, close, volume``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

CANONICAL_COLUMNS = ["open", "high", "low", "close", "volume"]

_TIME_COLUMN_NAMES = ("date", "datetime", "timestamp", "time", "unix", "open_time")

# Aliases seen in the wild for each canonical column, matched case-insensitively.
_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "open": ("open", "o"),
    "high": ("high", "h"),
    "low": ("low", "l"),
    "close": ("close", "c", "price", "last"),
    "volume": ("volume", "vol", "v", "volume_usd", "volume usd"),
    "adj_close": ("adj close", "adj_close", "adjclose", "adjusted close", "adjusted_close"),
}


class DataError(Exception):
    """Raised when a dataset cannot be loaded or fails validation."""


def list_datasets(data_dirs: list[Path]) -> dict[str, Path]:
    """Map dataset name (CSV filename without extension) -> path.

    Later directories win on name collisions, so a project-local ``data/``
    can shadow shared datasets.
    """
    found: dict[str, Path] = {}
    for d in data_dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.csv")):
            found[p.stem] = p
    return found


def _find_time_column(df: pd.DataFrame) -> str:
    lowered = {c.lower().strip(): c for c in df.columns}
    for name in _TIME_COLUMN_NAMES:
        if name in lowered:
            return lowered[name]
    # Fall back to the first column if it parses as datetimes.
    first = df.columns[0]
    sample = df[first].dropna().head(20)
    try:
        parsed = pd.to_datetime(sample, utc=True, format="mixed")
        if parsed.notna().all():
            return first
    except (ValueError, TypeError):
        pass
    raise DataError(
        f"could not find a timestamp column (looked for {_TIME_COLUMN_NAMES} "
        f"and tried the first column); columns present: {list(df.columns)}"
    )


def _parse_time(series: pd.Series) -> pd.DatetimeIndex:
    if pd.api.types.is_numeric_dtype(series):
        vals = series.astype("float64")
        med = float(np.nanmedian(vals))
        # Heuristic: epoch seconds are ~1e9-1e10 for modern dates, ms ~1e12+.
        unit = "ms" if med > 1e11 else "s"
        idx = pd.to_datetime(vals, unit=unit, utc=True)
    else:
        idx = pd.to_datetime(series, utc=True, format="mixed")
    return pd.DatetimeIndex(idx).tz_localize(None)


def normalize_ohlcv(raw: pd.DataFrame, *, name: str = "<frame>", use_adj_close: bool = False) -> pd.DataFrame:
    """Normalize an arbitrary OHLCV-ish frame to the canonical layout."""
    if raw.empty:
        raise DataError(f"{name}: file is empty")

    time_col = _find_time_column(raw)
    lowered = {c.lower().strip(): c for c in raw.columns if c != time_col}

    def pick(canon: str) -> str | None:
        for alias in _COLUMN_ALIASES[canon]:
            if alias in lowered:
                return lowered[alias]
        return None

    close_src = pick("adj_close") if use_adj_close else None
    if close_src is None:
        close_src = pick("close")
    if close_src is None:
        raise DataError(f"{name}: no close price column found (columns: {list(raw.columns)})")

    out = pd.DataFrame(index=_parse_time(raw[time_col]))
    out["close"] = pd.to_numeric(raw[close_src].to_numpy(), errors="coerce")

    for canon in ("open", "high", "low"):
        src = pick(canon)
        if src is not None:
            out[canon] = pd.to_numeric(raw[src].to_numpy(), errors="coerce")
    vol_src = pick("volume")
    out["volume"] = (
        pd.to_numeric(raw[vol_src].to_numpy(), errors="coerce") if vol_src is not None else 0.0
    )

    synthesized = [c for c in ("open", "high", "low") if c not in out.columns]
    if synthesized:
        log.warning("%s: columns %s missing, synthesizing from close", name, synthesized)
        for c in synthesized:
            out[c] = out["close"]

    out = out[CANONICAL_COLUMNS]
    out = out[out.index.notna() & out["close"].notna()]
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out["volume"] = out["volume"].fillna(0.0)
    # Patch any residual NaN in open/high/low from close so the engine
    # always has a usable price ladder.
    for c in ("open", "high", "low"):
        out[c] = out[c].fillna(out["close"])

    if (out["close"] <= 0).any():
        bad = int((out["close"] <= 0).sum())
        log.warning("%s: dropping %d rows with non-positive close", name, bad)
        out = out[out["close"] > 0]

    if len(out) < 10:
        raise DataError(f"{name}: only {len(out)} usable rows after cleaning — not enough to backtest")
    out = out.astype("float64")
    # Normalize the index resolution: pandas may parse dates as s/us/ns
    # depending on the source format; downstream code assumes one unit.
    out.index = pd.DatetimeIndex(out.index).as_unit("ns")
    return out


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample to a coarser timeframe, e.g. '1D', '4h', '1W'."""
    agg = df.resample(rule).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    return agg.dropna(subset=["close"])


def load_dataset(
    path: Path,
    *,
    timeframe: str | None = None,
    use_adj_close: bool = False,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Load one CSV into the canonical OHLCV frame."""
    path = Path(path)
    if not path.exists():
        raise DataError(f"dataset file not found: {path}")
    try:
        raw = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - pandas error text varies
        raise DataError(f"{path.name}: failed to parse CSV: {exc}") from exc
    df = normalize_ohlcv(raw, name=path.name, use_adj_close=use_adj_close)
    if timeframe:
        df = resample_ohlcv(df, timeframe)
    if start is not None:
        df = df[df.index >= pd.Timestamp(start)]
    if end is not None:
        df = df[df.index <= pd.Timestamp(end)]
    if len(df) < 10:
        raise DataError(f"{path.name}: fewer than 10 bars after timeframe/date filters")
    return df


def periods_per_year(index: pd.DatetimeIndex) -> float:
    """Estimate the number of bars per year from elapsed calendar time.

    Using elapsed time (rather than guessing from the bar interval) makes the
    estimate self-correcting for market calendars: daily equity data lands
    near 252, daily crypto near 365, intraday RTH sessions scale accordingly.
    """
    if len(index) < 2:
        return 252.0
    span_seconds = (index[-1] - index[0]).total_seconds()
    if span_seconds <= 0:
        return 252.0
    years = span_seconds / (365.25 * 86400.0)
    return max((len(index) - 1) / years, 1.0)
