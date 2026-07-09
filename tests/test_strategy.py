import pandas as pd
import pytest

from strategy_tester.strategy import Strategy, StrategyError, discover_strategies
from tests.conftest import make_ohlcv


def test_discovery_and_keys(tmp_path):
    (tmp_path / "alpha.py").write_text(
        "import pandas as pd\n"
        "from strategy_tester import Strategy\n"
        "class Alpha(Strategy):\n"
        "    name = 'alpha'\n"
        "    default_params = {'n': 3}\n"
        "    def generate_signals(self, data):\n"
        "        return pd.Series(1.0, index=data.index)\n"
        "class NoName(Strategy):\n"
        "    def generate_signals(self, data):\n"
        "        return pd.Series(0.0, index=data.index)\n"
    )
    (tmp_path / "_ignored.py").write_text("raise RuntimeError('must not import')\n")
    reg = discover_strategies([tmp_path])
    assert set(reg) == {"alpha", "no_name"}  # snake_case fallback


def test_discovery_import_error_is_loud(tmp_path):
    (tmp_path / "broken.py").write_text("import nonexistent_module_xyz\n")
    with pytest.raises(StrategyError, match="broken.py"):
        discover_strategies([tmp_path])


def test_duplicate_names_rejected(tmp_path):
    src = (
        "import pandas as pd\n"
        "from strategy_tester import Strategy\n"
        "class S(Strategy):\n"
        "    name = 'dupe'\n"
        "    def generate_signals(self, data):\n"
        "        return pd.Series(0.0, index=data.index)\n"
    )
    (tmp_path / "one.py").write_text(src)
    (tmp_path / "two.py").write_text(src)
    with pytest.raises(StrategyError, match="duplicate"):
        discover_strategies([tmp_path])


def test_unknown_param_rejected():
    class S(Strategy):
        name = "s"
        default_params = {"n": 5}

        def generate_signals(self, data):
            return pd.Series(0.0, index=data.index)

    with pytest.raises(StrategyError, match="unknown parameter"):
        S(bogus=1)
    assert S(n=9).params == {"n": 9}


def test_signals_validation_reindexes_and_fills():
    df = make_ohlcv(50)

    class Sparse(Strategy):
        name = "sparse"

        def generate_signals(self, data):
            return pd.Series(1.0, index=data.index[10:20])  # partial index

    sig = Sparse().signals(df)
    assert sig.index.equals(df.index)
    assert sig.iloc[0] == 0.0 and sig.iloc[15] == 1.0
    assert sig.notna().all()


def test_signals_wrong_type_rejected():
    df = make_ohlcv(30)

    class Bad(Strategy):
        name = "bad"

        def generate_signals(self, data):
            return [1.0] * len(data)

    with pytest.raises(StrategyError, match="Series"):
        Bad().signals(df)


def test_bundled_strategies_discoverable():
    from pathlib import Path

    reg = discover_strategies([Path(__file__).resolve().parents[1] / "strategies"])
    assert {"buy_and_hold", "sma_cross", "rsi_reversion",
            "bollinger_breakout", "donchian_breakout"} <= set(reg)
    # and they all produce valid signals on synthetic data
    df = make_ohlcv(400)
    for cls in reg.values():
        sig = cls().signals(df)
        assert sig.index.equals(df.index)
        assert sig.abs().max() <= 1.0
