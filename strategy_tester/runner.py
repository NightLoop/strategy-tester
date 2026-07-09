"""Run orchestration: datasets × strategies -> results tree for report/console.

For each dataset: load data, compute the train/OOS/forward periods, then for
each configured strategy optionally grid-search parameters on the train
period, run one continuous backtest over the full history, and compute
metrics per period. A buy-and-hold benchmark is added automatically when the
configured benchmark isn't already one of the run's strategies.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from strategy_tester import data as data_mod
from strategy_tester.config import RunConfig, StrategySpec
from strategy_tester.engine import BacktestResult, run_backtest
from strategy_tester.metrics import compute_metrics
from strategy_tester.optimize import OptimizationOutcome, build_grid, grid_search
from strategy_tester.splits import Period, compute_periods, slice_trades
from strategy_tester.strategy import Strategy, discover_strategies

log = logging.getLogger(__name__)


class RunError(Exception):
    pass


class _BuyAndHoldBenchmark(Strategy):
    """Implicit benchmark used when no buy_and_hold strategy file exists."""

    name = "buy_and_hold"
    description = "Long from the first bar, never exits."

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0, index=data.index)


@dataclass
class StrategyRun:
    label: str
    strategy_name: str
    description: str
    params: dict
    result: BacktestResult
    period_metrics: dict[str, dict[str, float]]  # period name -> metrics
    full_metrics: dict[str, float]
    optimization: OptimizationOutcome | None = None
    is_benchmark: bool = False


@dataclass
class DatasetRun:
    name: str
    df: pd.DataFrame
    periods: list[Period]
    periods_per_year: float
    strategy_runs: list[StrategyRun] = field(default_factory=list)


@dataclass
class RunResult:
    config: RunConfig
    dataset_runs: list[DatasetRun] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def period_names(self) -> list[str]:
        return [p.name for p in self.dataset_runs[0].periods] if self.dataset_runs else []


def run(config: RunConfig) -> RunResult:
    registry = discover_strategies(config.resolve_dirs(config.strategy_dirs))
    datasets = data_mod.list_datasets(config.resolve_dirs(config.data_dirs))

    wanted = config.data.datasets or sorted(datasets)
    if not wanted:
        raise RunError(
            f"no datasets found in {config.data_dirs}; drop a CSV there or set data.datasets"
        )
    missing = [d for d in wanted if d not in datasets]
    if missing:
        raise RunError(f"dataset(s) not found: {missing}; available: {sorted(datasets)}")

    if not config.strategies:
        raise RunError("no strategies configured; add entries under 'strategies:' in the config")
    unknown = [s.name for s in config.strategies if s.name not in registry]
    if unknown:
        raise RunError(
            f"strategy(ies) not found: {unknown}; available: {sorted(registry)} "
            f"(searched {config.strategy_dirs})"
        )

    result = RunResult(config=config)

    for ds_name in wanted:
        df = data_mod.load_dataset(
            datasets[ds_name],
            timeframe=config.data.timeframe,
            use_adj_close=config.data.use_adj_close,
            start=pd.Timestamp(config.data.start) if config.data.start else None,
            end=pd.Timestamp(config.data.end) if config.data.end else None,
        )
        periods = compute_periods(df.index, config.splits)
        ppy = config.periods_per_year or data_mod.periods_per_year(df.index)
        ds_run = DatasetRun(name=ds_name, df=df, periods=periods, periods_per_year=ppy)
        log.info(
            "dataset %s: %d bars %s → %s, %.0f bars/year",
            ds_name, len(df), df.index[0].date(), df.index[-1].date(), ppy,
        )

        for spec in config.strategies:
            ds_run.strategy_runs.append(
                _run_strategy(spec, registry[spec.name], ds_run, config, result.notes)
            )

        _ensure_benchmark(ds_run, registry, config, result.notes)
        result.dataset_runs.append(ds_run)

    return result


def _run_strategy(
    spec: StrategySpec,
    cls: type[Strategy],
    ds_run: DatasetRun,
    config: RunConfig,
    notes: list[str],
) -> StrategyRun:
    label = spec.label or spec.name
    optimization = None
    params = dict(spec.params)

    if spec.optimize.enabled:
        grid = build_grid(spec.optimize.grid, cls)
        optimization = grid_search(
            cls,
            fixed_params=spec.params,
            grid=grid,
            df=ds_run.df,
            train=ds_run.periods[0],
            engine_config=config.engine,
            objective=spec.optimize.objective,
            periods_per_year=ds_run.periods_per_year,
            max_combinations=spec.optimize.max_combinations,
        )
        params = {**spec.params, **optimization.best_params}
        log.info(
            "%s/%s: optimized %s -> %s (%d combinations)",
            ds_run.name, label, optimization.objective, optimization.best_params,
            optimization.n_combinations,
        )

    strategy = cls(**params)
    raw_signals = strategy.signals(ds_run.df)
    result = run_backtest(ds_run.df, raw_signals, config.engine)

    clip = config.engine.max_leverage
    if (raw_signals.abs() > clip + 1e-9).any():
        notes.append(
            f"{ds_run.name}/{label}: signals exceeded max_leverage={clip} and were clipped"
        )
    if not config.engine.allow_short and (raw_signals < -1e-9).any():
        notes.append(
            f"{ds_run.name}/{label}: short signals dropped (engine.allow_short is false)"
        )

    period_metrics = {
        p.name: compute_metrics(
            p.slice(result.net_returns),
            p.slice(result.held_pos),
            slice_trades(result.trades, p),
            ds_run.periods_per_year,
        )
        for p in ds_run.periods
    }
    full_metrics = compute_metrics(
        result.net_returns, result.held_pos, result.trades, ds_run.periods_per_year
    )

    if result.trades.empty and not _always_in_market(result):
        notes.append(f"{ds_run.name}/{label}: produced no trades — check the strategy logic")
    if float(result.equity.iloc[-1]) <= 0:
        notes.append(f"{ds_run.name}/{label}: equity hit zero (busted) during the run")

    return StrategyRun(
        label=label,
        strategy_name=spec.name,
        description=_describe(cls),
        params=strategy.params,
        result=result,
        period_metrics=period_metrics,
        full_metrics=full_metrics,
        optimization=optimization,
        is_benchmark=(config.report.benchmark is not None and label == config.report.benchmark),
    )


def _describe(cls: type[Strategy]) -> str:
    if cls.description:
        return cls.description
    doc = (cls.__doc__ or "").strip()
    return doc.splitlines()[0] if doc else ""


def _always_in_market(result: BacktestResult) -> bool:
    return bool((np.abs(result.target_pos.to_numpy()) > 1e-12).all())


def _ensure_benchmark(
    ds_run: DatasetRun,
    registry: dict[str, type[Strategy]],
    config: RunConfig,
    notes: list[str],
) -> None:
    bench = config.report.benchmark
    if not bench:
        return
    if any(r.label == bench for r in ds_run.strategy_runs):
        return  # already among the configured strategies (tagged in _run_strategy)

    cls = registry.get(bench)
    if cls is None:
        if bench == "buy_and_hold":
            cls = _BuyAndHoldBenchmark
        else:
            notes.append(
                f"benchmark '{bench}' not found among strategies; skipping benchmark "
                f"(available: {sorted(registry)})"
            )
            return

    spec = StrategySpec(name=cls.key(), label=bench)
    run_ = _run_strategy(spec, cls, ds_run, config, notes)
    run_.is_benchmark = True
    ds_run.strategy_runs.append(run_)
