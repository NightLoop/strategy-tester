import pandas as pd
import pytest

from strategy_tester.splits import Period, SplitError, compute_periods, slice_trades


@pytest.fixture
def index():
    return pd.date_range("2020-01-01", periods=1000, freq="D")


def test_fractions(index):
    periods = compute_periods(index, {"train": 0.6, "oos": 0.2, "forward": 0.2})
    assert [p.name for p in periods] == ["train", "oos", "forward"]
    assert periods[0].start == 0 and periods[-1].end == len(index)
    # contiguous, non-overlapping
    for a, b in zip(periods, periods[1:]):
        assert a.end == b.start
    assert periods[0].n_bars == 600
    assert periods[1].n_bars == 200


def test_fractions_must_sum_to_one(index):
    with pytest.raises(SplitError, match="sum to 1"):
        compute_periods(index, {"train": 0.5, "oos": 0.2, "forward": 0.2})


def test_two_way_split(index):
    periods = compute_periods(index, {"train": 0.7, "oos": 0.3})
    assert [p.name for p in periods] == ["train", "oos"]
    assert periods[-1].end == len(index)


def test_dates(index):
    periods = compute_periods(
        index,
        {
            "train": {"start": "2020-01-01"},
            "oos": {"start": "2021-06-01"},
            "forward": {"start": "2022-01-01"},
        },
    )
    assert periods[0].start == 0
    assert index[periods[1].start] == pd.Timestamp("2021-06-01")
    assert index[periods[2].start] == pd.Timestamp("2022-01-01")
    assert periods[0].end == periods[1].start  # end defaults to next start
    assert periods[2].end == len(index)


def test_dates_with_gap_and_end(index):
    periods = compute_periods(
        index,
        {
            "train": {"start": "2020-01-01", "end": "2020-12-31"},
            "oos": {"start": "2021-06-01"},
        },
    )
    assert index[periods[0].end - 1] == pd.Timestamp("2020-12-31")
    assert index[periods[1].start] == pd.Timestamp("2021-06-01")


def test_dates_overlap_rejected(index):
    with pytest.raises(SplitError, match="overlap"):
        compute_periods(
            index,
            {
                "train": {"start": "2020-01-01", "end": "2021-06-01"},
                "oos": {"start": "2021-01-01"},
            },
        )


def test_min_bars(index):
    with pytest.raises(SplitError, match="minimum"):
        compute_periods(index, {"train": 0.999, "oos": 0.0005, "forward": 0.0005})


def test_requires_train(index):
    with pytest.raises(SplitError, match="train"):
        compute_periods(index, {"oos": 0.5, "forward": 0.5})


def test_mixing_forms_rejected(index):
    with pytest.raises(SplitError, match="mixing"):
        compute_periods(index, {"train": 0.6, "oos": {"start": "2021-01-01"}})


def test_yaml_date_objects(index):
    import datetime

    periods = compute_periods(
        index,
        {"train": {"start": datetime.date(2020, 1, 1)}, "oos": {"start": datetime.date(2022, 1, 1)}},
    )
    assert index[periods[1].start] == pd.Timestamp("2022-01-01")


def test_slice_trades(index):
    trades = pd.DataFrame(
        {
            "entry_time": [index[10], index[500], index[900]],
            "return_pct": [1.0, 2.0, 3.0],
        }
    )
    p = Period("oos", 400, 800, index[400], index[799])
    out = slice_trades(trades, p)
    assert list(out["return_pct"]) == [2.0]
