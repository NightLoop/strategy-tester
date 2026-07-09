import math

import numpy as np
import pandas as pd
import pytest

from strategy_tester.metrics import compute_metrics, objective_value, trade_metrics


def series(vals):
    return pd.Series(vals, dtype="float64")


def empty_trades():
    return pd.DataFrame(columns=["return_pct", "bars_held"])


def test_total_return_and_cagr():
    r = series([0.01] * 252)
    m = compute_metrics(r, series([1.0] * 252), empty_trades(), periods_per_year=252)
    expected_total = (1.01**252 - 1) * 100
    assert m["total_return_pct"] == pytest.approx(expected_total)
    # exactly one year of bars -> CAGR == total return
    assert m["cagr_pct"] == pytest.approx(expected_total)


def test_sharpe_of_known_series():
    rng = np.random.default_rng(0)
    r = series(rng.normal(0.001, 0.01, 5000))
    m = compute_metrics(r, series(np.ones(5000)), empty_trades(), periods_per_year=252)
    expected = r.mean() / r.std(ddof=1) * math.sqrt(252)
    assert m["sharpe"] == pytest.approx(expected)


def test_sharpe_nan_when_flat():
    r = series([0.0] * 100)
    m = compute_metrics(r, series([0.0] * 100), empty_trades(), periods_per_year=252)
    assert math.isnan(m["sharpe"])
    assert m["total_return_pct"] == 0.0


def test_max_drawdown_known_path():
    # equity path: 1 -> 2 -> 1 -> 3  => max drawdown -50%
    rets = series([1.0, -0.5, 2.0])
    m = compute_metrics(rets, series([1.0] * 3), empty_trades(), periods_per_year=252)
    assert m["max_drawdown_pct"] == pytest.approx(-50.0)


def test_exposure():
    m = compute_metrics(
        series([0.0] * 10),
        series([0, 0, 1, 1, 1, 0, -1, -1, 0, 0]),
        empty_trades(),
        periods_per_year=252,
    )
    assert m["exposure_pct"] == pytest.approx(50.0)


def test_trade_metrics():
    trades = pd.DataFrame(
        {"return_pct": [10.0, -5.0, 15.0, -10.0], "bars_held": [10, 5, 20, 5]}
    )
    m = trade_metrics(trades)
    assert m["n_trades"] == 4
    assert m["win_rate_pct"] == pytest.approx(50.0)
    assert m["profit_factor"] == pytest.approx(25.0 / 15.0)
    assert m["avg_trade_pct"] == pytest.approx(2.5)
    assert m["avg_bars_held"] == pytest.approx(10.0)


def test_profit_factor_no_losses():
    m = trade_metrics(pd.DataFrame({"return_pct": [5.0, 3.0], "bars_held": [1, 2]}))
    assert math.isnan(m["profit_factor"])
    assert m["win_rate_pct"] == 100.0


def test_objective_value_nan_is_minus_inf():
    assert objective_value({"sharpe": float("nan")}, "sharpe") == -math.inf
    assert objective_value({"sharpe": 1.5}, "sharpe") == 1.5
    # max_drawdown is negative; "maximize" prefers the shallower drawdown
    assert objective_value({"max_drawdown_pct": -10.0}, "max_drawdown") > objective_value(
        {"max_drawdown_pct": -30.0}, "max_drawdown"
    )
    with pytest.raises(ValueError):
        objective_value({}, "nope")
