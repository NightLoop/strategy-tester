"""Vectorized backtest engine.

Execution model
---------------
``generate_signals`` returns the *target position* decided on each bar's
close. The engine converts that into realized returns without lookahead:

* ``fill="close"`` (default): the trade executes at the close of the decision
  bar. The position decided at bar ``t`` therefore earns the close-to-close
  return of bar ``t+1`` onward; per bar the equity growth factor is::

      growth[t] = (1 + pos[t-1] * cc_ret[t]) * (1 - turnover[t] * cost)

* ``fill="next_open"``: the trade executes at the next bar's open. Equity is
  still marked at each close, so bar ``t`` composes the overnight gap (held at
  the old position), the fill cost, and the open-to-close move (held at the
  new position)::

      growth[t] = (1 + pos[t-2] * gap_ret[t])
                * (1 - turnover[t] * cost)
                * (1 + pos[t-1] * intra_ret[t])

Costs
-----
``fee_pct`` and ``slippage_pct`` are charged per side: each fill multiplies
equity by ``1 - turnover * (fee_pct + slippage_pct)/100``, i.e. a full round
trip of a unit position multiplies equity by ``(1 - cost)²``.

Trades
------
Trades are reconstructed from position changes: a trade opens when the
position leaves zero, closes when it returns to zero or flips sign (a flip
closes one trade and opens the next). Scaling in/out without a sign change is
treated as one trade; its recorded return uses the price path and direction
only, which is exact for unit-sized (+1/0/-1) strategies and approximate for
fractional sizing. Equity, returns, and all bar-level metrics are always
computed from the full fractional position and are exact either way.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FILL_MODES = ("close", "next_open")

TRADE_COLUMNS = [
    "entry_time",
    "exit_time",
    "direction",
    "size",
    "entry_price",
    "exit_price",
    "bars_held",
    "return_pct",
    "is_open",
]


@dataclass
class EngineConfig:
    initial_capital: float = 10_000.0
    fee_pct: float = 0.1  # percent per side
    slippage_pct: float = 0.0  # percent per side
    fill: str = "close"
    allow_short: bool = True
    max_leverage: float = 1.0

    def __post_init__(self) -> None:
        if self.fill not in FILL_MODES:
            raise ValueError(f"fill must be one of {FILL_MODES}, got {self.fill!r}")
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        if self.fee_pct < 0 or self.slippage_pct < 0:
            raise ValueError("fees and slippage cannot be negative")
        if self.max_leverage <= 0:
            raise ValueError("max_leverage must be positive")

    @property
    def cost_rate(self) -> float:
        """Fractional cost per unit of turnover (per side)."""
        return (self.fee_pct + self.slippage_pct) / 100.0


@dataclass
class BacktestResult:
    """Everything the metrics/report layers need about one strategy run."""

    index: pd.DatetimeIndex
    target_pos: pd.Series  # position decided at each bar's close
    held_pos: pd.Series  # position actually held during each bar (for exposure)
    gross_returns: pd.Series
    net_returns: pd.Series
    equity: pd.Series  # in currency, starts at initial_capital
    turnover: pd.Series  # |Δposition| charged on each bar
    trades: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=TRADE_COLUMNS))
    config: EngineConfig = field(default_factory=EngineConfig)


def run_backtest(df: pd.DataFrame, target_pos: pd.Series, config: EngineConfig) -> BacktestResult:
    """Run one strategy's target positions through the execution model."""
    n = len(df)
    if n < 3:
        raise ValueError("need at least 3 bars to backtest")

    pos = (
        pd.to_numeric(target_pos, errors="coerce")
        .reindex(df.index)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .astype("float64")
    )
    lo = -config.max_leverage if config.allow_short else 0.0
    pos = pos.clip(lower=lo, upper=config.max_leverage)

    close = df["close"].to_numpy(dtype="float64")
    open_ = df["open"].to_numpy(dtype="float64")
    p = pos.to_numpy(dtype="float64")

    cc_ret = np.zeros(n)
    cc_ret[1:] = close[1:] / close[:-1] - 1.0

    # Exact multiplicative accounting: equity earns the position's price
    # return, and each fill costs `turnover * cost_rate` as a fraction of
    # equity at the moment of the fill.
    if config.fill == "close":
        held = np.concatenate(([0.0], p[:-1]))  # pos[t-1] held during bar t
        gross = held * cc_ret
        # Trade executes at close[t]; turnover charged on bar t.
        turnover = np.abs(np.diff(p, prepend=0.0))
        growth = (1.0 + gross) * (1.0 - turnover * config.cost_rate)
        fill_pos = p
        fill_price = close
    else:  # next_open
        pos_m1 = np.concatenate(([0.0], p[:-1]))
        pos_m2 = np.concatenate(([0.0, 0.0], p[:-2]))
        gap_ret = np.zeros(n)
        gap_ret[1:] = open_[1:] / close[:-1] - 1.0
        intra_ret = close / open_ - 1.0
        intra_ret[0] = 0.0
        gross = (1.0 + pos_m2 * gap_ret) * (1.0 + pos_m1 * intra_ret) - 1.0
        # Trade decided at t-1 executes at open[t]; turnover charged on bar t,
        # between the gap segment (old position) and the intrabar segment (new).
        turnover = np.abs(pos_m1 - pos_m2)
        growth = (
            (1.0 + pos_m2 * gap_ret)
            * (1.0 - turnover * config.cost_rate)
            * (1.0 + pos_m1 * intra_ret)
        )
        held = pos_m1
        fill_pos = pos_m1
        fill_price = open_

    net = np.maximum(growth - 1.0, -1.0)  # equity cannot go below zero
    equity = config.initial_capital * np.cumprod(1.0 + net)

    trades = _extract_trades(df.index, fill_pos, fill_price, close, config.cost_rate)

    return BacktestResult(
        index=df.index,
        target_pos=pos,
        held_pos=pd.Series(held, index=df.index),
        gross_returns=pd.Series(gross, index=df.index),
        net_returns=pd.Series(net, index=df.index),
        equity=pd.Series(equity, index=df.index),
        turnover=pd.Series(turnover, index=df.index),
        trades=trades,
        config=config,
    )


def _extract_trades(
    index: pd.DatetimeIndex,
    fill_pos: np.ndarray,
    fill_price: np.ndarray,
    close: np.ndarray,
    cost_rate: float,
) -> pd.DataFrame:
    """Reconstruct discrete trades from the filled position series.

    ``fill_pos[t]`` is the position in force starting at ``fill_price[t]`` on
    bar ``t`` (close of t for close fills, open of t for next-open fills).
    """
    rows: list[dict] = []
    open_trade: dict | None = None
    n = len(fill_pos)

    for t in range(n):
        cur = fill_pos[t]
        prev = fill_pos[t - 1] if t > 0 else 0.0
        if cur == prev:
            continue
        cur_sign = np.sign(cur)
        prev_sign = np.sign(prev)
        if open_trade is not None and cur_sign != prev_sign:
            rows.append(_close_trade(open_trade, index[t], fill_price[t], t, cost_rate))
            open_trade = None
        if open_trade is None and cur_sign != 0:
            open_trade = {
                "entry_time": index[t],
                "entry_price": fill_price[t],
                "entry_bar": t,
                "direction": int(cur_sign),
                "size": abs(cur),
            }
        # Same-sign size change: same trade, nothing to record.

    if open_trade is not None:
        row = _close_trade(open_trade, index[-1], close[-1], n - 1, cost_rate, is_open=True)
        rows.append(row)

    trades = pd.DataFrame(rows, columns=TRADE_COLUMNS)
    return trades


def _close_trade(
    trade: dict,
    exit_time,
    exit_price: float,
    exit_bar: int,
    cost_rate: float,
    is_open: bool = False,
) -> dict:
    d = trade["direction"]
    gross = d * (exit_price / trade["entry_price"] - 1.0)
    sides = 1 if is_open else 2  # an open trade hasn't paid its exit cost yet
    return {
        "entry_time": trade["entry_time"],
        "exit_time": exit_time,
        "direction": d,
        "size": trade["size"],
        "entry_price": trade["entry_price"],
        "exit_price": exit_price,
        "bars_held": exit_bar - trade["entry_bar"],
        "return_pct": (gross - sides * cost_rate) * 100.0,
        "is_open": is_open,
    }
