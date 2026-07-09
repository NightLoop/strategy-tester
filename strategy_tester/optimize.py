"""Parameter optimization: exhaustive grid search scored on the TRAIN period.

The full continuous backtest runs for every parameter combination, but the
objective only ever sees metrics computed from train-period bars and trades.
Out-of-sample and forward periods play no part in selection — that is the
whole point: they stay honest.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field

import pandas as pd

from strategy_tester.engine import EngineConfig, run_backtest
from strategy_tester.metrics import compute_metrics, objective_value
from strategy_tester.splits import Period, slice_trades
from strategy_tester.strategy import Strategy

log = logging.getLogger(__name__)


class OptimizeError(Exception):
    pass


@dataclass
class OptimizationOutcome:
    objective: str
    best_params: dict
    #: one row per combination: {"params": {...}, "objective_value": float,
    #: plus a few headline train metrics}, sorted best-first.
    table: list[dict] = field(default_factory=list)
    n_combinations: int = 0


def build_grid(spec_grid: dict, strategy_cls: type[Strategy]) -> dict:
    grid = dict(spec_grid) if spec_grid else dict(strategy_cls.param_grid)
    if not grid:
        raise OptimizeError(
            f"optimization enabled for '{strategy_cls.key()}' but no grid given: "
            f"set optimize.grid in the config or param_grid on the class"
        )
    unknown = set(grid) - set(strategy_cls.default_params)
    if unknown and strategy_cls.default_params:
        raise OptimizeError(
            f"'{strategy_cls.key()}': grid parameter(s) {sorted(unknown)} not in "
            f"default_params {sorted(strategy_cls.default_params)}"
        )
    return grid


def iter_combinations(grid: dict):
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        yield dict(zip(keys, values))


def grid_search(
    strategy_cls: type[Strategy],
    fixed_params: dict,
    grid: dict,
    df: pd.DataFrame,
    train: Period,
    engine_config: EngineConfig,
    objective: str,
    periods_per_year: float,
    max_combinations: int = 5000,
) -> OptimizationOutcome:
    if train.name != "train":
        raise OptimizeError("optimization must be scored on the 'train' period")

    overlap = set(fixed_params) & set(grid)
    if overlap:
        log.warning(
            "%s: params %s are both fixed and in the grid; the grid takes precedence",
            strategy_cls.key(),
            sorted(overlap),
        )

    n_comb = 1
    for v in grid.values():
        n_comb *= len(v)
    if n_comb > max_combinations:
        raise OptimizeError(
            f"grid for '{strategy_cls.key()}' has {n_comb} combinations "
            f"(> max_combinations={max_combinations}); shrink the grid or raise the cap"
        )

    rows: list[dict] = []
    for combo in iter_combinations(grid):
        params = {**fixed_params, **combo}
        strat = strategy_cls(**params)
        result = run_backtest(df, strat.signals(df), engine_config)
        m = compute_metrics(
            train.slice(result.net_returns),
            train.slice(result.held_pos),
            slice_trades(result.trades, train),
            periods_per_year,
        )
        rows.append(
            {
                "params": combo,
                "objective_value": objective_value(m, objective),
                "train_total_return_pct": m["total_return_pct"],
                "train_sharpe": m["sharpe"],
                "train_max_drawdown_pct": m["max_drawdown_pct"],
                "train_n_trades": m["n_trades"],
            }
        )

    # Stable sort keeps grid order among ties -> deterministic winner.
    rows.sort(key=lambda r: r["objective_value"], reverse=True)
    best = rows[0]
    if best["objective_value"] == float("-inf"):
        log.warning(
            "%s: no parameter combination produced a defined %s on the train period; "
            "falling back to the first grid combination",
            strategy_cls.key(),
            objective,
        )
    return OptimizationOutcome(
        objective=objective,
        best_params=dict(best["params"]),
        table=rows,
        n_combinations=n_comb,
    )
