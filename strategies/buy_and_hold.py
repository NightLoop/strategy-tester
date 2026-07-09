import pandas as pd

from strategy_tester import Strategy


class BuyAndHold(Strategy):
    name = "buy_and_hold"
    description = "Long from the first bar, never exits. The benchmark to beat."
    default_params = {}

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0, index=data.index)
