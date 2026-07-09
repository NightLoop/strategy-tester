"""Performance metrics.

All metrics are computed from per-bar *net* returns (after costs) within a
period, plus the trades attributed to that period. Percent-style metrics are
returned as percent numbers (12.5 means 12.5%). Metrics that are undefined on
the given slice (e.g. Sharpe with zero variance, profit factor with no losing
trades) come back as ``nan`` and render as "—" downstream.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

#: metric key -> (display name, higher_is_better) — drives tables and the optimizer.
METRIC_INFO: dict[str, tuple[str, bool]] = {
    "total_return_pct": ("Total return %", True),
    "cagr_pct": ("CAGR %", True),
    "sharpe": ("Sharpe", True),
    "sortino": ("Sortino", True),
    "volatility_pct": ("Volatility % (ann.)", False),
    "max_drawdown_pct": ("Max drawdown %", False),
    "calmar": ("Calmar", True),
    "exposure_pct": ("Exposure %", None),  # type: ignore[dict-item]
    "n_trades": ("Trades", None),  # type: ignore[dict-item]
    "win_rate_pct": ("Win rate %", True),
    "profit_factor": ("Profit factor", True),
    "avg_trade_pct": ("Avg trade %", True),
    "avg_bars_held": ("Avg bars held", None),  # type: ignore[dict-item]
}

#: Metrics accepted as optimization objectives (all maximized; drawdown is
#: negated so "maximize" is uniform).
OBJECTIVES = ("sharpe", "sortino", "cagr", "total_return", "calmar", "max_drawdown")


def compute_metrics(
    returns: pd.Series,
    held_pos: pd.Series,
    trades: pd.DataFrame,
    periods_per_year: float,
) -> dict[str, float]:
    r = returns.to_numpy(dtype="float64")
    n = len(r)
    out: dict[str, float] = {}
    if n == 0:
        return {k: math.nan for k in METRIC_INFO}

    equity = np.cumprod(1.0 + r)
    total = equity[-1] - 1.0
    years = n / periods_per_year

    out["total_return_pct"] = total * 100.0
    out["cagr_pct"] = (
        ((equity[-1]) ** (1.0 / years) - 1.0) * 100.0 if equity[-1] > 0 and years > 0 else math.nan
    )

    std = r.std(ddof=1) if n > 1 else 0.0
    mean = r.mean()
    out["volatility_pct"] = std * math.sqrt(periods_per_year) * 100.0
    out["sharpe"] = (mean / std) * math.sqrt(periods_per_year) if std > 0 else math.nan

    downside = np.sqrt(np.mean(np.square(np.minimum(r, 0.0))))
    out["sortino"] = (mean / downside) * math.sqrt(periods_per_year) if downside > 0 else math.nan

    peak = np.maximum.accumulate(equity)
    dd = equity / peak - 1.0
    mdd = float(dd.min())  # <= 0
    out["max_drawdown_pct"] = mdd * 100.0
    cagr = out["cagr_pct"]
    out["calmar"] = (cagr / abs(mdd * 100.0)) if (mdd < 0 and not math.isnan(cagr)) else math.nan

    exp = held_pos.to_numpy(dtype="float64")
    out["exposure_pct"] = float(np.mean(np.abs(exp) > 1e-12)) * 100.0 if len(exp) else math.nan

    out.update(trade_metrics(trades))
    return out


def trade_metrics(trades: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    n = len(trades)
    out["n_trades"] = float(n)
    if n == 0:
        out.update(
            win_rate_pct=math.nan,
            profit_factor=math.nan,
            avg_trade_pct=math.nan,
            avg_bars_held=math.nan,
        )
        return out
    rets = trades["return_pct"].to_numpy(dtype="float64")
    wins = rets[rets > 0]
    losses = rets[rets < 0]
    out["win_rate_pct"] = len(wins) / n * 100.0
    out["profit_factor"] = float(wins.sum() / abs(losses.sum())) if losses.size else math.nan
    out["avg_trade_pct"] = float(rets.mean())
    out["avg_bars_held"] = float(trades["bars_held"].mean())
    return out


def objective_value(metrics: dict[str, float], objective: str) -> float:
    """Value to *maximize* for an optimization objective; nan -> -inf."""
    key = {
        "sharpe": "sharpe",
        "sortino": "sortino",
        "cagr": "cagr_pct",
        "total_return": "total_return_pct",
        "calmar": "calmar",
        "max_drawdown": "max_drawdown_pct",
    }.get(objective)
    if key is None:
        raise ValueError(f"unknown objective {objective!r}; choose from {OBJECTIVES}")
    v = metrics.get(key, math.nan)
    if v is None or math.isnan(v):
        return -math.inf
    # max_drawdown_pct is <= 0; maximizing it minimizes the drawdown magnitude.
    return float(v)
