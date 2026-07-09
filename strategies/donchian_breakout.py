import numpy as np
import pandas as pd

from strategy_tester import Strategy


class DonchianBreakout(Strategy):
    name = "donchian_breakout"
    description = "Turtle-style channel breakout: long above the N-bar high, exit below the M-bar low."
    default_params = {"entry": 55, "exit": 20}
    param_grid = {"entry": [20, 55, 100], "exit": [10, 20, 50]}

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        entry_n = int(self.params["entry"])
        exit_n = int(self.params["exit"])
        # shift(1): breakout of the PRIOR N-bar extreme, so the signal bar's
        # own high/low doesn't trivially trigger it.
        upper = data["high"].rolling(entry_n).max().shift(1)
        lower = data["low"].rolling(exit_n).min().shift(1)

        state = pd.Series(np.nan, index=data.index)
        state[data["close"] > upper] = 1.0
        state[data["close"] < lower] = 0.0
        return state.ffill().fillna(0.0)
