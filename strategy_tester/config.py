"""Run configuration: YAML parsing, defaults, validation.

A run config looks like::

    data:
      datasets: [sample_trend_daily]   # CSV names in the data dirs, no extension
      timeframe: null                  # optional pandas resample rule, e.g. "1W"
      start: null                      # optional date filters applied before splitting
      end: null

    splits:
      train: 0.6
      oos: 0.2
      forward: 0.2

    engine:
      initial_capital: 10000
      fee_pct: 0.1
      slippage_pct: 0.05
      fill: close            # or next_open
      allow_short: true
      max_leverage: 1.0

    strategies:
      - name: buy_and_hold
      - name: sma_cross
        params: {fast: 10}
      - name: rsi_reversion
        optimize: true                       # grid-search on the train period
      - name: sma_cross
        label: sma_cross_opt
        optimize:
          objective: sharpe
          grid: {fast: [5, 10, 20], slow: [50, 100, 200]}

    report:
      output_dir: reports
      benchmark: buy_and_hold

    periods_per_year: null   # override annualization, else inferred from data
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from strategy_tester.engine import EngineConfig
from strategy_tester.metrics import OBJECTIVES


class ConfigError(Exception):
    """Raised when the run config is malformed."""


@dataclass
class OptimizeSpec:
    enabled: bool = False
    objective: str = "sharpe"
    grid: dict = field(default_factory=dict)  # empty -> use strategy.param_grid
    max_combinations: int = 5000


@dataclass
class StrategySpec:
    name: str
    label: str | None = None  # display label override (needed to run one strategy twice)
    params: dict = field(default_factory=dict)
    optimize: OptimizeSpec = field(default_factory=OptimizeSpec)


@dataclass
class DataSpec:
    datasets: list[str] = field(default_factory=list)
    timeframe: str | None = None
    start: str | None = None
    end: str | None = None
    use_adj_close: bool = False


@dataclass
class ReportSpec:
    output_dir: str = "reports"
    benchmark: str | None = "buy_and_hold"
    max_trades_shown: int = 200


@dataclass
class RunConfig:
    data: DataSpec = field(default_factory=DataSpec)
    splits: dict = field(default_factory=lambda: {"train": 0.6, "oos": 0.2, "forward": 0.2})
    engine: EngineConfig = field(default_factory=EngineConfig)
    strategies: list[StrategySpec] = field(default_factory=list)
    report: ReportSpec = field(default_factory=ReportSpec)
    periods_per_year: float | None = None
    strategy_dirs: list[str] = field(default_factory=lambda: ["strategies"])
    data_dirs: list[str] = field(default_factory=lambda: ["data"])
    config_path: Path | None = None

    def resolve_dirs(self, dirs: list[str]) -> list[Path]:
        """Resolve relative dirs against the config file location, then CWD."""
        base = self.config_path.parent if self.config_path else Path.cwd()
        out = []
        for d in dirs:
            p = Path(d)
            out.append(p if p.is_absolute() else (base / p))
        return out


def _as_date_str(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, (_dt.date, _dt.datetime)):
        return v.isoformat()
    return str(v)


def _require_mapping(node, what: str) -> dict:
    if node is None:
        return {}
    if not isinstance(node, dict):
        raise ConfigError(f"'{what}' section must be a mapping, got {type(node).__name__}")
    return node


def _check_keys(node: dict, allowed: set[str], what: str) -> None:
    extra = set(node) - allowed
    if extra:
        raise ConfigError(f"unknown key(s) in '{what}': {sorted(extra)} (allowed: {sorted(allowed)})")


def parse_optimize(node) -> OptimizeSpec:
    if node is None or node is False:
        return OptimizeSpec(enabled=False)
    if node is True:
        return OptimizeSpec(enabled=True)
    node = _require_mapping(node, "optimize")
    _check_keys(node, {"objective", "grid", "max_combinations"}, "optimize")
    spec = OptimizeSpec(
        enabled=True,
        objective=str(node.get("objective", "sharpe")),
        grid=_require_mapping(node.get("grid"), "optimize.grid"),
        max_combinations=int(node.get("max_combinations", 5000)),
    )
    if spec.objective not in OBJECTIVES:
        raise ConfigError(f"optimize.objective must be one of {OBJECTIVES}, got {spec.objective!r}")
    for k, v in spec.grid.items():
        if not isinstance(v, (list, tuple)) or not v:
            raise ConfigError(f"optimize.grid.{k} must be a non-empty list of candidate values")
    return spec


def parse_config(doc: dict, config_path: Path | None = None) -> RunConfig:
    doc = _require_mapping(doc, "config")
    _check_keys(
        doc,
        {"data", "splits", "engine", "strategies", "report", "periods_per_year",
         "strategy_dirs", "data_dirs"},
        "config",
    )

    data_node = _require_mapping(doc.get("data"), "data")
    _check_keys(data_node, {"datasets", "timeframe", "start", "end", "use_adj_close"}, "data")
    datasets = data_node.get("datasets") or []
    if isinstance(datasets, str):
        datasets = [datasets]
    if not isinstance(datasets, list) or not all(isinstance(d, str) for d in datasets):
        raise ConfigError("data.datasets must be a list of dataset names")
    data = DataSpec(
        datasets=datasets,
        timeframe=data_node.get("timeframe") or None,
        start=_as_date_str(data_node.get("start")),
        end=_as_date_str(data_node.get("end")),
        use_adj_close=bool(data_node.get("use_adj_close", False)),
    )

    engine_node = _require_mapping(doc.get("engine"), "engine")
    _check_keys(
        engine_node,
        {"initial_capital", "fee_pct", "slippage_pct", "fill", "allow_short", "max_leverage"},
        "engine",
    )
    try:
        engine = EngineConfig(
            initial_capital=float(engine_node.get("initial_capital", 10_000.0)),
            fee_pct=float(engine_node.get("fee_pct", 0.1)),
            slippage_pct=float(engine_node.get("slippage_pct", 0.0)),
            fill=str(engine_node.get("fill", "close")),
            allow_short=bool(engine_node.get("allow_short", True)),
            max_leverage=float(engine_node.get("max_leverage", 1.0)),
        )
    except ValueError as exc:
        raise ConfigError(f"engine: {exc}") from exc

    strat_node = doc.get("strategies") or []
    if not isinstance(strat_node, list):
        raise ConfigError("'strategies' must be a list")
    strategies: list[StrategySpec] = []
    for i, item in enumerate(strat_node):
        if isinstance(item, str):
            item = {"name": item}
        item = _require_mapping(item, f"strategies[{i}]")
        _check_keys(item, {"name", "label", "params", "optimize"}, f"strategies[{i}]")
        if "name" not in item:
            raise ConfigError(f"strategies[{i}] is missing 'name'")
        strategies.append(
            StrategySpec(
                name=str(item["name"]),
                label=(str(item["label"]) if item.get("label") else None),
                params=_require_mapping(item.get("params"), f"strategies[{i}].params"),
                optimize=parse_optimize(item.get("optimize")),
            )
        )
    labels = [s.label or s.name for s in strategies]
    dupes = {l for l in labels if labels.count(l) > 1}
    if dupes:
        raise ConfigError(
            f"duplicate strategy label(s) {sorted(dupes)}; give repeated strategies "
            f"distinct 'label' values"
        )

    report_node = _require_mapping(doc.get("report"), "report")
    _check_keys(report_node, {"output_dir", "benchmark", "max_trades_shown"}, "report")
    benchmark = report_node.get("benchmark", "buy_and_hold")
    report = ReportSpec(
        output_dir=str(report_node.get("output_dir", "reports")),
        benchmark=(str(benchmark) if benchmark else None),
        max_trades_shown=int(report_node.get("max_trades_shown", 200)),
    )

    ppy = doc.get("periods_per_year")

    def _dir_list(key: str, default: list[str]) -> list[str]:
        v = doc.get(key, default)
        if isinstance(v, str):
            v = [v]
        if not isinstance(v, list):
            raise ConfigError(f"'{key}' must be a list of directories")
        return [str(d) for d in v]

    return RunConfig(
        data=data,
        splits=_require_mapping(doc.get("splits"), "splits") or {"train": 0.6, "oos": 0.2, "forward": 0.2},
        engine=engine,
        strategies=strategies,
        report=report,
        periods_per_year=(float(ppy) if ppy else None),
        strategy_dirs=_dir_list("strategy_dirs", ["strategies"]),
        data_dirs=_dir_list("data_dirs", ["data"]),
        config_path=config_path,
    )


def load_config(path: str | Path) -> RunConfig:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    with open(path) as f:
        try:
            doc = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    return parse_config(doc or {}, config_path=path.resolve())
