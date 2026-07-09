"""Copy this file to create a new strategy (files starting with _ are ignored).

Checklist:
  1. Copy to strategies/my_strategy.py
  2. Rename the class, set `name`, `default_params`, and optionally `param_grid`
  3. Implement generate_signals() returning the target position per bar
  4. Add it to config.yaml under `strategies:` — done

Rules of the road:
  * `data` is an OHLCV DataFrame (columns: open, high, low, close, volume)
    with a DatetimeIndex covering the FULL history (train + OOS + forward).
  * Return a pd.Series aligned to data.index: +1 long, -1 short, 0 flat,
    fractional values for partial sizing. NaN is treated as flat.
  * The value at bar t is the position you want AFTER bar t's close — the
    engine delays execution for you. Never use future bars (no .shift(-1),
    no lookahead) or your backtest will lie to you.
  * Vectorized pandas/numpy is preferred (fast under optimization), but a
    plain Python loop building the Series is fine too.
"""

import pandas as pd

from strategy_tester import Strategy


class MyStrategy(Strategy):
    name = "my_strategy"
    description = "One line describing the idea."

    # Parameters the config can override, with their defaults.
    default_params = {"lookback": 50}

    # Optional: search space used when the config sets `optimize: true`.
    param_grid = {"lookback": [20, 50, 100, 200]}

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        lookback = self.params["lookback"]
        sma = data["close"].rolling(lookback).mean()
        long = (data["close"] > sma).astype(float)  # 1.0 above SMA, else 0.0
        return long
