import numpy as np
import pandas as pd
import pytest


def make_ohlcv(n=300, start="2020-01-01", freq="D", seed=3, drift=0.0005, vol=0.01):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq=freq)
    ret = rng.normal(drift, vol, n)
    close = 100.0 * np.exp(np.cumsum(ret))
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1] * (1 + rng.normal(0, 0.001, n - 1))
    hi = np.maximum(open_, close) * 1.005
    lo = np.minimum(open_, close) * 0.995
    return pd.DataFrame(
        {"open": open_, "high": hi, "low": lo, "close": close, "volume": 1000.0},
        index=idx,
    )


@pytest.fixture
def ohlcv():
    return make_ohlcv()
