import numpy as np
import pandas as pd
import pytest

from strategy_tester.engine import EngineConfig
from strategy_tester.optimize import OptimizeError, build_grid, grid_search
from strategy_tester.splits import compute_periods
from strategy_tester.strategy import Strategy
from tests.conftest import make_ohlcv


class Threshold(Strategy):
    """Long when close > its rolling mean * mult — param landscape is smooth."""

    name = "threshold"
    default_params = {"window": 20, "mult": 1.0}
    param_grid = {"window": [10, 20], "mult": [0.9, 1.0, 1.1]}

    def generate_signals(self, data):
        ma = data["close"].rolling(int(self.params["window"])).mean()
        return (data["close"] > ma * self.params["mult"]).astype(float)


class LookaheadCheat(Strategy):
    """Uses tomorrow's return when cheat=1 — must dominate train but the
    optimizer must still only ever see train-period metrics."""

    name = "cheat"
    default_params = {"cheat": 0}
    param_grid = {"cheat": [0, 1]}

    def generate_signals(self, data):
        if self.params["cheat"]:
            fwd = data["close"].pct_change().shift(-1).fillna(0)
            return (fwd > 0).astype(float)
        return pd.Series(1.0, index=data.index)


def test_grid_search_scores_on_train_only():
    df = make_ohlcv(600, seed=11)
    periods = compute_periods(df.index, {"train": 0.5, "oos": 0.25, "forward": 0.25})
    out = grid_search(
        Threshold,
        fixed_params={},
        grid=Threshold.param_grid,
        df=df,
        train=periods[0],
        engine_config=EngineConfig(fee_pct=0.1),
        objective="sharpe",
        periods_per_year=365,
    )
    assert out.n_combinations == 6
    assert len(out.table) == 6
    # table is sorted best-first and best_params matches its head
    vals = [r["objective_value"] for r in out.table]
    assert vals == sorted(vals, reverse=True)
    assert out.best_params == out.table[0]["params"]

    # Recompute the winner's train sharpe independently and compare.
    from strategy_tester.engine import run_backtest
    from strategy_tester.metrics import compute_metrics
    from strategy_tester.splits import slice_trades

    strat = Threshold(**out.best_params)
    res = run_backtest(df, strat.signals(df), EngineConfig(fee_pct=0.1))
    m = compute_metrics(
        periods[0].slice(res.net_returns),
        periods[0].slice(res.held_pos),
        slice_trades(res.trades, periods[0]),
        365,
    )
    assert out.table[0]["train_sharpe"] == pytest.approx(m["sharpe"])


def test_optimizer_rejects_non_train_period():
    df = make_ohlcv(400, seed=1)
    periods = compute_periods(df.index, {"train": 0.5, "oos": 0.5})
    with pytest.raises(OptimizeError, match="train"):
        grid_search(
            Threshold, {}, Threshold.param_grid, df, periods[1],
            EngineConfig(), "sharpe", 365,
        )


def test_max_combinations_enforced():
    df = make_ohlcv(100, seed=1)
    periods = compute_periods(df.index, {"train": 0.6, "oos": 0.4})
    with pytest.raises(OptimizeError, match="combinations"):
        grid_search(
            Threshold, {}, {"window": list(range(100)), "mult": list(range(100))},
            df, periods[0], EngineConfig(), "sharpe", 365, max_combinations=50,
        )


def test_build_grid_falls_back_to_class_grid():
    assert build_grid({}, Threshold) == Threshold.param_grid
    assert build_grid({"window": [5]}, Threshold) == {"window": [5]}
    with pytest.raises(OptimizeError, match="no grid"):
        class NoGrid(Strategy):
            name = "nogrid"
            default_params = {"a": 1}

            def generate_signals(self, data):
                return pd.Series(0.0, index=data.index)

        build_grid({}, NoGrid)


def test_build_grid_rejects_unknown_params():
    with pytest.raises(OptimizeError, match="not in"):
        build_grid({"bogus": [1, 2]}, Threshold)


def test_cheat_strategy_wins_train_demonstrating_scoring():
    """Sanity check of the harness itself: a lookahead strategy maximizes the
    train objective, which is exactly why judgment must come from OOS/forward."""
    df = make_ohlcv(500, seed=13, vol=0.02)
    periods = compute_periods(df.index, {"train": 0.6, "oos": 0.4})
    out = grid_search(
        LookaheadCheat, {}, LookaheadCheat.param_grid, df, periods[0],
        EngineConfig(fee_pct=0.0), "total_return", 365,
    )
    assert out.best_params == {"cheat": 1}
