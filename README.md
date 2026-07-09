# strategy-tester

A backtesting platform for comparing trading strategies side by side, with
first-class **train / out-of-sample / forward-test** periods — the workflow
TradingView makes hard: tune parameters in-sample, then see honestly whether
the edge survives on data the optimizer never touched.

![Report: equity curves with shaded train/OOS/forward regions and metric tables](docs/report-light.png)
<sub>Dark theme: [docs/report-dark.png](docs/report-dark.png) — toggle is built into the report.</sub>

**What you get**

- **Multiple strategies, one run** — every strategy (plus a buy-and-hold
  benchmark) backtested over the same data and compared per period.
- **Train / OOS / forward splits** — by fractions or explicit dates. One
  continuous simulation; the periods partition the *evaluation*, so indicators
  never restart at a boundary.
- **Optimization done honestly** — optional grid search scored **only on the
  train period**; OOS and forward always use the frozen parameters. The report
  shows the degradation (Sharpe "retention") explicitly.
- **Interactive HTML report** — equity curves with shaded periods, drawdowns,
  crosshair tooltips, log scale, dark/light theme, per-period metric tables,
  optimization tables, trade lists. One self-contained file, no internet needed.
- **Easy to extend** — a new strategy is one Python file in `strategies/`; a
  new dataset is one CSV in `data/`.

## Quickstart

```bash
pip install -e .            # or: pip install pandas numpy pyyaml
python -m strategy_tester run           # runs config.yaml on the bundled sample data
# open reports/report_latest.html in a browser
```

`strategy-tester run` prints a per-period summary to the terminal and writes
the full report to `reports/`. `strategy-tester list` shows every discovered
strategy and dataset.

## Adding a strategy

Copy `strategies/_template.py` to `strategies/my_strategy.py`:

```python
from strategy_tester import Strategy

class MyStrategy(Strategy):
    name = "my_strategy"
    default_params = {"lookback": 50}
    param_grid = {"lookback": [20, 50, 100, 200]}   # used by optimize: true

    def generate_signals(self, data):
        # data: OHLCV DataFrame over the FULL history (train + OOS + forward)
        sma = data["close"].rolling(self.params["lookback"]).mean()
        return (data["close"] > sma).astype(float)
```

`generate_signals` returns the **target position per bar**: `+1` long, `-1`
short, `0` flat, fractions for partial sizing, NaN = flat. The value at bar
`t` is the position you want *after* bar `t` closes — the engine applies the
execution delay, so as long as you don't reach into future rows (no
`.shift(-1)`), the backtest cannot look ahead.

Then reference it in `config.yaml`:

```yaml
strategies:
  - name: my_strategy                    # defaults
  - name: my_strategy                    # a tuned variant of the same strategy
    label: my_strategy_opt
    optimize: {objective: sharpe}        # grid-searched on the train period only
```

## Adding data

Drop a CSV into `data/` — the filename becomes the dataset name. Only a
timestamp and a close column are required; column names are matched
case-insensitively, rows are sorted and de-duplicated, and missing OHLV
columns are synthesized. See `data/README.md` for details and for fetching
real data (stooq / Binance / yfinance):

```bash
python scripts/fetch_data.py binance BTCUSDT --interval 1d --start 2018-01-01
python scripts/fetch_data.py stooq spy.us
```

The bundled `sample_*_daily.csv` files are synthetic (one trending, one
mean-reverting) so the repo works out of the box — swap in real data before
drawing real conclusions.

## Configuration

Everything lives in `config.yaml` (any path works: `strategy-tester run my.yaml`).

```yaml
data:
  datasets: [sample_trend_daily, sample_meanrev_daily]  # compare across markets
  timeframe: null              # optional resample, e.g. "1W", "4h"

splits:                        # fractions summing to 1 ...
  train: 0.6
  oos: 0.2
  forward: 0.2
# splits:                      # ... or explicit dates
#   train:   {start: 2016-01-01}
#   oos:     {start: 2021-06-01}
#   forward: {start: 2023-03-01}

engine:
  initial_capital: 10000
  fee_pct: 0.1                 # percent per side
  slippage_pct: 0.05           # percent per side
  fill: close                  # or next_open
  allow_short: true
  max_leverage: 1.0

strategies:
  - name: buy_and_hold
  - name: sma_cross
  - name: rsi_reversion
    optimize:
      objective: sharpe        # sharpe|sortino|cagr|total_return|calmar|max_drawdown
      grid: {period: [7, 14, 21], low: [20, 25, 30], exit: [50, 55, 60]}

report:
  output_dir: reports
  benchmark: buy_and_hold      # gray line, excluded from "best" highlighting
```

## How the periods work

```
|——————————— train (in-sample) ———————————|——— OOS ———|—— forward ——|
     parameters may be fitted here          frozen params only
```

- **Train** — the only data the optimizer ever scores. In-sample results are
  *expected* to look good; treat them as an upper bound.
- **Out-of-sample** — the first honest read. The report's "OOS retention"
  column (OOS Sharpe ÷ train Sharpe) makes degradation visible at a glance.
- **Forward test** — data untouched even by your own iteration loop. Keep it
  sacred: if you tweak strategies after peeking at forward results, it has
  become part of your training set. Re-cut the splits when that happens.

## Methodology (what the engine actually does)

- **No lookahead**: signals are decided on a bar's close and filled at that
  close (`fill: close`) or the next bar's open (`fill: next_open`); returns
  accrue only after the fill. Regression tests enforce this.
- **Costs**: every position change pays `fee + slippage` proportional to the
  traded size (exact multiplicative accounting).
- **One continuous simulation** per strategy; per-period metrics slice the
  same return stream, so period results always reconcile with the full run.
- **Trades** are attributed to the period containing their entry; trade
  returns assume unit sizing (equity and all bar-level metrics are exact for
  fractional sizing too).
- **Annualization** is inferred from actual bar density (≈252/yr for equity
  daily data, ≈365 for crypto), overridable via `periods_per_year`.

**Limitations to keep in mind**: single-instrument strategies (no portfolio /
cross-sectional logic yet), no intrabar stop-loss/take-profit simulation
(model exits in your signal logic instead), fills at close/next-open only, and
costs are proportional (no fixed minimums or borrow fees).

## Development

```bash
pip install -e .[dev]
pytest
```

Layout: `strategy_tester/` (engine, metrics, splits, optimizer, runner,
report), `strategies/` (your strategies, auto-discovered), `data/` (your
CSVs), `tests/`.

Charts are rendered by [uPlot](https://github.com/leeoniya/uPlot) (MIT),
vendored in `strategy_tester/report/assets/`.
