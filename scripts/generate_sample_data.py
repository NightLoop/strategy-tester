#!/usr/bin/env python3
"""Regenerate the bundled synthetic sample datasets (deterministic, seeded).

Two daily series, ~9 years each, designed to exercise different strategy
families:

* sample_trend_daily    — regime-switching drift (long bull/bear phases with
                          chop in between); trend followers should shine here.
* sample_meanrev_daily  — a slowly drifting fair value with strongly
                          mean-reverting noise; RSI-style reversion territory.

Usage: python scripts/generate_sample_data.py [output_dir]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _to_ohlcv(dates: pd.DatetimeIndex, close: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    n = len(close)
    gap = rng.normal(0.0, 0.002, n)
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1] * (1.0 + gap[1:])
    span = np.abs(rng.normal(0.0, 0.008, n))
    hi = np.maximum(open_, close) * (1.0 + span)
    lo = np.minimum(open_, close) * (1.0 - span)
    volume = np.exp(rng.normal(13.0, 0.35, n)).round(0)
    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": open_.round(4),
            "high": hi.round(4),
            "low": lo.round(4),
            "close": close.round(4),
            "volume": volume,
        }
    )


def make_trend(n: int = 3287, seed: int = 7) -> pd.DataFrame:
    """Regime-switching geometric walk starting 2016-01-01 (daily incl. weekends)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2016-01-01", periods=n, freq="D")

    # Draw regimes: (annualized drift, annualized vol, avg length in days)
    regimes = [(1.20, 0.45, 260), (-0.70, 0.75, 130), (0.05, 0.30, 180)]  # bull, bear, chop
    probs = [0.40, 0.25, 0.35]
    mu = np.empty(n)
    sigma = np.empty(n)
    i = 0
    while i < n:
        k = rng.choice(len(regimes), p=probs)
        drift, vol, avg_len = regimes[k]
        length = max(20, int(rng.exponential(avg_len)))
        j = min(n, i + length)
        mu[i:j] = drift
        sigma[i:j] = vol
        i = j

    dt = 1.0 / 365.0
    shocks = rng.standard_normal(n)
    log_ret = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shocks
    close = 100.0 * np.exp(np.cumsum(log_ret))
    return _to_ohlcv(dates, close, rng)


def make_meanrev(n: int = 3287, seed: int = 21) -> pd.DataFrame:
    """Ornstein-Uhlenbeck around a slow drift, starting 2016-01-01 (daily)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2016-01-01", periods=n, freq="D")

    dt = 1.0 / 365.0
    fair = np.cumsum(rng.normal(0.03 * dt, 0.02 * np.sqrt(dt), n))  # slow log-drift
    theta, vol = 8.0, 0.55
    x = np.zeros(n)  # log deviation from fair value
    for t in range(1, n):
        x[t] = x[t - 1] - theta * x[t - 1] * dt + vol * np.sqrt(dt) * rng.standard_normal()
    close = 50.0 * np.exp(fair + x)
    return _to_ohlcv(dates, close, rng)


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in [
        ("sample_trend_daily", make_trend()),
        ("sample_meanrev_daily", make_meanrev()),
    ]:
        path = out_dir / f"{name}.csv"
        frame.to_csv(path, index=False)
        print(f"wrote {path} ({len(frame)} bars, {frame['date'].iloc[0]} → {frame['date'].iloc[-1]})")


if __name__ == "__main__":
    main()
