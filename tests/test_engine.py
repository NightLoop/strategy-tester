import numpy as np
import pandas as pd
import pytest

from strategy_tester.engine import EngineConfig, run_backtest
from tests.conftest import make_ohlcv


def cfg(**kw):
    base = dict(initial_capital=10_000.0, fee_pct=0.0, slippage_pct=0.0, fill="close")
    base.update(kw)
    return EngineConfig(**base)


def test_no_lookahead_close_fill(ohlcv):
    """A position decided at bar k earns returns only from bar k+1 onward."""
    n = len(ohlcv)
    k = 50
    pos = pd.Series(0.0, index=ohlcv.index)
    pos.iloc[k:] = 1.0
    res = run_backtest(ohlcv, pos, cfg())

    assert (res.net_returns.iloc[: k + 1] == 0).all()  # nothing before or at fill bar
    expected = ohlcv["close"].iloc[k + 1] / ohlcv["close"].iloc[k] - 1
    assert res.net_returns.iloc[k + 1] == pytest.approx(expected)


def test_lookahead_would_change_result(ohlcv):
    """Shifting signals forward by one bar must change the equity (guards the shift)."""
    sig = (ohlcv["close"].pct_change().fillna(0) > 0).astype(float)
    honest = run_backtest(ohlcv, sig, cfg())
    cheat = run_backtest(ohlcv, sig.shift(-1).fillna(0.0), cfg())
    assert honest.equity.iloc[-1] != pytest.approx(cheat.equity.iloc[-1])


def test_buy_and_hold_matches_price_ratio(ohlcv):
    pos = pd.Series(1.0, index=ohlcv.index)
    res = run_backtest(ohlcv, pos, cfg())
    expected = ohlcv["close"].iloc[-1] / ohlcv["close"].iloc[0]
    assert res.equity.iloc[-1] / 10_000.0 == pytest.approx(expected)


def test_costs_charged_per_side(ohlcv):
    """One round trip of a unit position costs 2 * (fee + slippage)."""
    pos = pd.Series(0.0, index=ohlcv.index)
    pos.iloc[10:20] = 1.0
    free = run_backtest(ohlcv, pos, cfg())
    costly = run_backtest(ohlcv, pos, cfg(fee_pct=0.1, slippage_pct=0.05))

    total_turnover = costly.turnover.sum()
    assert total_turnover == pytest.approx(2.0)
    # Multiplicative cost accounting: each side multiplies equity by (1 - r).
    ratio_free = free.equity.iloc[-1] / 10_000.0
    ratio_costly = costly.equity.iloc[-1] / 10_000.0
    r = 0.0015  # (fee + slippage) per unit turnover
    assert ratio_costly / ratio_free == pytest.approx((1 - r) ** 2, rel=1e-12)


def test_short_positions(ohlcv):
    pos = pd.Series(-1.0, index=ohlcv.index)
    res = run_backtest(ohlcv, pos, cfg())
    rets = ohlcv["close"].pct_change().iloc[2:]
    np.testing.assert_allclose(res.net_returns.iloc[2:], -rets, rtol=1e-9)


def test_allow_short_false_clips(ohlcv):
    pos = pd.Series(-1.0, index=ohlcv.index)
    res = run_backtest(ohlcv, pos, cfg(allow_short=False))
    assert (res.target_pos == 0).all()
    assert res.equity.iloc[-1] == pytest.approx(10_000.0)


def test_max_leverage_clips(ohlcv):
    pos = pd.Series(5.0, index=ohlcv.index)
    res = run_backtest(ohlcv, pos, cfg(max_leverage=2.0))
    assert res.target_pos.max() == pytest.approx(2.0)


def test_nan_signals_are_flat(ohlcv):
    pos = pd.Series(np.nan, index=ohlcv.index)
    pos.iloc[100:] = 1.0
    res = run_backtest(ohlcv, pos, cfg())
    assert (res.net_returns.iloc[:101] == 0).all()
    assert res.turnover.sum() == pytest.approx(1.0)


def test_next_open_fill_uses_open_prices(ohlcv):
    """next_open: position decided at t fills at open[t+1]; bar t+1 return is
    close[t+1]/open[t+1]-1 on the new position (no gap exposure)."""
    k = 30
    pos = pd.Series(0.0, index=ohlcv.index)
    pos.iloc[k:] = 1.0
    res = run_backtest(ohlcv, pos, cfg(fill="next_open"))

    assert (res.net_returns.iloc[: k + 1] == 0).all()
    o, c = ohlcv["open"].to_numpy(), ohlcv["close"].to_numpy()
    expected_fill_bar = c[k + 1] / o[k + 1] - 1.0
    assert res.net_returns.iloc[k + 1] == pytest.approx(expected_fill_bar)
    # bar k+2 onward: full close-to-close exposure incl. the overnight gap
    expected_next = c[k + 2] / c[k + 1] - 1.0
    assert res.net_returns.iloc[k + 2] == pytest.approx(expected_next)


def test_trade_extraction_long_flat():
    df = make_ohlcv(50, seed=1)
    pos = pd.Series(0.0, index=df.index)
    pos.iloc[5:10] = 1.0
    pos.iloc[20:30] = 1.0
    res = run_backtest(df, pos, cfg())
    t = res.trades
    assert len(t) == 2
    assert list(t["direction"]) == [1, 1]
    assert not t["is_open"].any()
    assert t.iloc[0]["entry_time"] == df.index[5]
    assert t.iloc[0]["exit_time"] == df.index[10]
    assert t.iloc[0]["bars_held"] == 5
    expected = (df["close"].iloc[10] / df["close"].iloc[5] - 1) * 100
    assert t.iloc[0]["return_pct"] == pytest.approx(expected)


def test_trade_extraction_flip_and_open_end():
    df = make_ohlcv(50, seed=2)
    pos = pd.Series(0.0, index=df.index)
    pos.iloc[10:20] = 1.0
    pos.iloc[20:] = -1.0  # flip long -> short, stays open to the end
    res = run_backtest(df, pos, cfg())
    t = res.trades
    assert len(t) == 2
    assert list(t["direction"]) == [1, -1]
    assert t.iloc[0]["exit_time"] == df.index[20]  # flip closes the long
    assert bool(t.iloc[1]["is_open"])
    short_ret = -(df["close"].iloc[-1] / df["close"].iloc[20] - 1) * 100
    assert t.iloc[1]["return_pct"] == pytest.approx(short_ret)


def test_trade_costs_in_returns():
    df = make_ohlcv(50, seed=4)
    pos = pd.Series(0.0, index=df.index)
    pos.iloc[5:10] = 1.0
    res = run_backtest(df, pos, cfg(fee_pct=0.1))
    gross = (df["close"].iloc[10] / df["close"].iloc[5] - 1) * 100
    assert res.trades.iloc[0]["return_pct"] == pytest.approx(gross - 0.2)


def test_equity_floors_at_zero():
    df = make_ohlcv(60, seed=5)
    df.loc[df.index[30], "close"] = df["close"].iloc[29] * 0.1  # -90% bar
    pos = pd.Series(2.0, index=df.index)  # 2x leverage -> -180% -> bust
    res = run_backtest(df, pos, cfg(max_leverage=2.0))
    assert res.equity.iloc[30] == pytest.approx(0.0)
    assert (res.equity.iloc[30:] == 0).all()
