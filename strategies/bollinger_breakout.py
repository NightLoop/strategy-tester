import numpy as np
import pandas as pd

from strategy_tester import Strategy


class BollingerBreakout(Strategy):
    name = "bollinger_breakout"
    description = "Volatility breakout: long on a close above the upper band, exit at the middle band."
    default_params = {"period": 20, "num_std": 2.0}
    param_grid = {"period": [10, 20, 40], "num_std": [1.5, 2.0, 2.5]}

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        period = int(self.params["period"])
        k = float(self.params["num_std"])
        close = data["close"]
        mid = close.rolling(period).mean()
        std = close.rolling(period).std()
        upper = mid + k * std

        state = pd.Series(np.nan, index=data.index)
        state[close > upper] = 1.0
        state[close < mid] = 0.0
        return state.ffill().fillna(0.0)
