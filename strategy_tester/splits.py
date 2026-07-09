"""Train / out-of-sample / forward-test period splitting.

Two ways to define the split in the config:

Fractions of the dataset (must sum to 1)::

    splits:
      train: 0.6
      oos: 0.2
      forward: 0.2

Explicit dates (ends default to the next period's start / the last bar)::

    splits:
      train:   {start: 2015-01-01}
      oos:     {start: 2021-01-01}
      forward: {start: 2023-01-01, end: 2024-12-31}

Semantics: strategies always compute their indicators over the full
continuous history (so the OOS period does not restart indicator warmup), and
one continuous backtest is run over all bars. Periods only partition the
*evaluation*: per-period metrics are computed from the bar returns inside
each period, and trades are attributed to the period containing their entry.
Parameter optimization sees train-period metrics only.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass

import pandas as pd

PERIOD_ORDER = ["train", "oos", "forward"]

PERIOD_LABELS = {
    "train": "Train (in-sample)",
    "oos": "Out-of-sample",
    "forward": "Forward test",
}

MIN_BARS = 5


class SplitError(Exception):
    """Raised when a split spec is invalid for the given data."""


@dataclass(frozen=True)
class Period:
    name: str
    start: int  # bar index, inclusive
    end: int  # bar index, exclusive
    start_time: pd.Timestamp
    end_time: pd.Timestamp  # timestamp of the last bar in the period

    @property
    def label(self) -> str:
        return PERIOD_LABELS.get(self.name, self.name)

    @property
    def n_bars(self) -> int:
        return self.end - self.start

    def slice(self, obj):
        """Positional slice of a Series/DataFrame aligned to the run index."""
        return obj.iloc[self.start : self.end]

    def contains_time(self, ts) -> bool:
        return self.start_time <= ts <= self.end_time


def compute_periods(index: pd.DatetimeIndex, spec: dict) -> list[Period]:
    """Turn a config split spec into concrete bar-index periods."""
    if not spec:
        spec = {"train": 0.6, "oos": 0.2, "forward": 0.2}

    unknown = set(spec) - set(PERIOD_ORDER)
    if unknown:
        raise SplitError(f"unknown split period(s) {sorted(unknown)}; use {PERIOD_ORDER}")

    values = [spec[name] for name in PERIOD_ORDER if name in spec]
    names = [name for name in PERIOD_ORDER if name in spec]
    if not names or "train" not in names:
        raise SplitError("splits must at least define a 'train' period")

    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        bounds = _bounds_from_fractions(len(index), names, [float(v) for v in values])
    elif all(isinstance(v, dict) for v in values):
        bounds = _bounds_from_dates(index, names, values)
    else:
        raise SplitError(
            "splits must be either all fractions (train: 0.6) or all "
            "date ranges (train: {start: ..., end: ...}); mixing is ambiguous"
        )

    periods = []
    for name, (s, e) in zip(names, bounds):
        if e - s < MIN_BARS:
            raise SplitError(
                f"period '{name}' has only {e - s} bars (minimum {MIN_BARS}); "
                f"dataset has {len(index)} bars — adjust the splits"
            )
        periods.append(
            Period(name=name, start=s, end=e, start_time=index[s], end_time=index[e - 1])
        )
    return periods


def _bounds_from_fractions(n: int, names: list[str], fracs: list[float]) -> list[tuple[int, int]]:
    if any(f <= 0 for f in fracs):
        # A zero fraction should simply be omitted from the spec.
        raise SplitError(f"split fractions must be positive, got {dict(zip(names, fracs))}")
    total = sum(fracs)
    if abs(total - 1.0) > 0.01:
        raise SplitError(f"split fractions must sum to 1, got {total:.3f}")
    bounds = []
    start = 0
    acc = 0.0
    for i, f in enumerate(fracs):
        acc += f
        end = n if i == len(fracs) - 1 else int(round(n * acc / total))
        bounds.append((start, end))
        start = end
    return bounds


def _to_timestamp(value, what: str) -> pd.Timestamp:
    if isinstance(value, pd.Timestamp):
        ts = value
    elif isinstance(value, (_dt.date, _dt.datetime, str)):
        ts = pd.Timestamp(value)
    else:
        raise SplitError(f"cannot parse {what} as a date: {value!r}")
    return ts.tz_localize(None) if ts.tzinfo is not None else ts


def _bounds_from_dates(index: pd.DatetimeIndex, names: list[str], specs: list[dict]) -> list[tuple[int, int]]:
    starts: list[pd.Timestamp | None] = []
    ends: list[pd.Timestamp | None] = []
    for name, s in zip(names, specs):
        extra = set(s) - {"start", "end"}
        if extra:
            raise SplitError(f"period '{name}': unknown keys {sorted(extra)} (use start/end)")
        starts.append(_to_timestamp(s["start"], f"{name}.start") if "start" in s else None)
        ends.append(_to_timestamp(s["end"], f"{name}.end") if "end" in s else None)

    if starts[0] is None:
        starts[0] = index[0]
    for i, name in enumerate(names):
        if starts[i] is None:
            raise SplitError(f"period '{name}' needs a start date")

    bounds = []
    for i, name in enumerate(names):
        s_idx = int(index.searchsorted(starts[i], side="left"))
        if ends[i] is not None:
            e_idx = int(index.searchsorted(ends[i], side="right"))
        elif i + 1 < len(names):
            e_idx = int(index.searchsorted(starts[i + 1], side="left"))
        else:
            e_idx = len(index)
        bounds.append((s_idx, e_idx))

    for (s1, e1), (s2, e2), n1, n2 in zip(bounds, bounds[1:], names, names[1:]):
        if s2 < e1:
            raise SplitError(f"periods '{n1}' and '{n2}' overlap; check the dates")
    return bounds


def slice_trades(trades: pd.DataFrame, period: Period) -> pd.DataFrame:
    """Trades attributed to a period = trades entered inside it."""
    if trades.empty:
        return trades
    mask = (trades["entry_time"] >= period.start_time) & (trades["entry_time"] <= period.end_time)
    return trades[mask]
