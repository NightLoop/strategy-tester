import pandas as pd

from strategy_tester import Strategy


class SmaCross(Strategy):
    name = "sma_cross"
    description = "Classic trend following: long when the fast SMA is above the slow SMA."
    default_params = {"fast": 20, "slow": 100, "allow_short": False}
    param_grid = {"fast": [10, 20, 50], "slow": [100, 150, 200]}

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        fast = int(self.params["fast"])
        slow = int(self.params["slow"])
        if fast >= slow:
            # Degenerate combination (can appear during grid search): stay flat.
            return pd.Series(0.0, index=data.index)
        fast_ma = data["close"].rolling(fast).mean()
        slow_ma = data["close"].rolling(slow).mean()
        pos = (fast_ma > slow_ma).astype(float)
        if self.params["allow_short"]:
            pos = pos * 2.0 - 1.0  # 1 -> long, 0 -> short
            pos[slow_ma.isna()] = 0.0  # stay flat during warmup
        return pos
