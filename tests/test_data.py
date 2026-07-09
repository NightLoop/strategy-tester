import numpy as np
import pandas as pd
import pytest

from strategy_tester.data import (
    DataError,
    list_datasets,
    load_dataset,
    normalize_ohlcv,
    periods_per_year,
    resample_ohlcv,
)


def test_normalize_messy_csv_columns():
    raw = pd.DataFrame(
        {
            "Date": ["2020-01-03", "2020-01-01", "2020-01-02", "2020-01-03"] + [f"2020-01-{d:02d}" for d in range(4, 14)],
            "Open": np.linspace(10, 11, 14),
            "HIGH": np.linspace(11, 12, 14),
            "low": np.linspace(9, 10, 14),
            "Close ": np.linspace(10, 11, 14),  # trailing space
            "Volume": range(14),
        }
    )
    df = normalize_ohlcv(raw, name="messy")
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.is_monotonic_increasing
    assert not df.index.duplicated().any()
    assert len(df) == 13  # dupe 2020-01-03 dropped (keep last)


def test_normalize_close_only():
    raw = pd.DataFrame(
        {"timestamp": pd.date_range("2021-01-01", periods=20, freq="D"), "price": range(1, 21)}
    )
    df = normalize_ohlcv(raw, name="close-only")
    assert (df["open"] == df["close"]).all()
    assert (df["volume"] == 0).all()


def test_normalize_epoch_seconds_and_ms():
    ts = pd.date_range("2022-01-01", periods=15, freq="h")
    secs = ((ts - pd.Timestamp(0)) // pd.Timedelta(seconds=1)).astype("int64")
    raw_s = pd.DataFrame({"time": secs, "close": range(1, 16)})
    raw_ms = pd.DataFrame({"time": secs * 1000, "close": range(1, 16)})
    df_s = normalize_ohlcv(raw_s, name="s")
    df_ms = normalize_ohlcv(raw_ms, name="ms")
    assert df_s.index[0] == pd.Timestamp("2022-01-01")
    assert df_s.index.equals(df_ms.index)


def test_normalize_rejects_no_close():
    raw = pd.DataFrame({"date": pd.date_range("2021-01-01", periods=12), "foo": range(12)})
    with pytest.raises(DataError, match="close"):
        normalize_ohlcv(raw, name="x")


def test_normalize_drops_bad_rows():
    raw = pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=15, freq="D"),
            "close": [10.0] * 5 + [np.nan] + [-1.0] + [10.0] * 8,
        }
    )
    df = normalize_ohlcv(raw, name="bad")
    assert len(df) == 13
    assert (df["close"] > 0).all()


def test_load_dataset_and_listing(tmp_path):
    p = tmp_path / "my_data.csv"
    pd.DataFrame(
        {"date": pd.date_range("2020-01-01", periods=40, freq="D").strftime("%Y-%m-%d"),
         "close": np.linspace(1, 2, 40)}
    ).to_csv(p, index=False)
    found = list_datasets([tmp_path])
    assert found == {"my_data": p}
    df = load_dataset(p, start=pd.Timestamp("2020-01-05"), end=pd.Timestamp("2020-02-01"))
    assert df.index[0] == pd.Timestamp("2020-01-05")
    assert df.index[-1] == pd.Timestamp("2020-02-01")


def test_resample():
    idx = pd.date_range("2021-01-01", periods=48, freq="h")
    df = pd.DataFrame(
        {"open": 1.0, "high": 2.0, "low": 0.5, "close": np.arange(48, dtype=float) + 1, "volume": 1.0},
        index=idx,
    )
    out = resample_ohlcv(df, "1D")
    assert len(out) == 2
    assert out["close"].iloc[0] == 24.0
    assert out["volume"].iloc[0] == 24.0
    assert out["open"].iloc[0] == 1.0


def test_periods_per_year_daily_crypto_vs_stocks():
    crypto = pd.date_range("2020-01-01", periods=365 * 2, freq="D")
    assert periods_per_year(crypto) == pytest.approx(365, rel=0.02)
    stocks = pd.bdate_range("2020-01-01", periods=505)
    assert periods_per_year(stocks) == pytest.approx(252, rel=0.05)
