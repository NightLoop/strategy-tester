import numpy as np
import pandas as pd

from strategy_tester import Strategy


def rsi(close: pd.Series, period: int) -> pd.Series:
    """Wilder's RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    out = 100.0 - 100.0 / (1.0 + rs)
    return out.fillna(50.0)


class RsiReversion(Strategy):
    name = "rsi_reversion"
    description = "Mean reversion: buy oversold (RSI below `low`), exit when RSI recovers past `exit`."
    default_params = {"period": 14, "low": 30, "exit": 55}
    param_grid = {"period": [7, 14, 21], "low": [20, 25, 30], "exit": [50, 55, 60]}

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        r = rsi(data["close"], int(self.params["period"]))
        low = float(self.params["low"])
        exit_ = float(self.params["exit"])

        # Stateful enter/exit thresholds: long from RSI < low until RSI > exit.
        # NaN bars inherit the previous state via ffill; exit wins on conflict.
        state = pd.Series(np.nan, index=data.index)
        state[r < low] = 1.0
        state[r > exit_] = 0.0
        return state.ffill().fillna(0.0)
