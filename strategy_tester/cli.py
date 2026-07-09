"""Command-line interface.

    strategy-tester run [config.yaml] [--output DIR] [--no-report]
    strategy-tester list [config.yaml]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from strategy_tester import __version__, data as data_mod
from strategy_tester.config import ConfigError, load_config
from strategy_tester.strategy import StrategyError, discover_strategies

log = logging.getLogger("strategy_tester")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="strategy-tester",
        description="Backtest and compare trading strategies across train / "
        "out-of-sample / forward-test periods.",
    )
    parser.add_argument("--version", action="version", version=f"strategy-tester {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run the backtests defined in a config file")
    p_run.add_argument("config", nargs="?", default="config.yaml", help="path to config YAML (default: config.yaml)")
    p_run.add_argument("-o", "--output", default=None, help="report output directory (overrides config)")
    p_run.add_argument("--no-report", action="store_true", help="skip the HTML report")
    p_run.add_argument("-q", "--quiet", action="store_true", help="only warnings and errors")
    p_run.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    p_list = sub.add_parser("list", help="list discovered strategies and datasets")
    p_list.add_argument("config", nargs="?", default="config.yaml", help="config used for directories (optional)")

    args = parser.parse_args(argv)
    level = logging.WARNING if getattr(args, "quiet", False) else (
        logging.DEBUG if getattr(args, "verbose", False) else logging.INFO
    )
    logging.basicConfig(level=level, format="%(levelname)s %(message)s")

    try:
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "list":
            return _cmd_list(args)
    except (ConfigError, StrategyError, data_mod.DataError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # runner errors carry a readable message
        from strategy_tester.optimize import OptimizeError
        from strategy_tester.runner import RunError
        from strategy_tester.splits import SplitError

        if isinstance(exc, (RunError, SplitError, OptimizeError, ValueError)):
            print(f"error: {exc}", file=sys.stderr)
            return 2
        raise
    return 0


def _load(args) -> "object":
    path = Path(args.config)
    if not path.exists() and args.config == "config.yaml":
        raise ConfigError(
            "no config.yaml in the current directory — pass a config path, or start "
            "from the example in the repository root"
        )
    return load_config(path)


def _cmd_run(args) -> int:
    from strategy_tester import console
    from strategy_tester.report import build_report
    from strategy_tester.runner import run

    config = _load(args)
    result = run(config)
    print()
    print(console.render(result))
    if not args.no_report:
        path = build_report(result, output_dir=args.output)
        print(f"report: {path}")
    return 0


def _cmd_list(args) -> int:
    try:
        config = _load(args)
    except ConfigError:
        from strategy_tester.config import RunConfig

        config = RunConfig()  # defaults: ./strategies, ./data

    registry = discover_strategies(config.resolve_dirs(config.strategy_dirs))
    print(f"strategies ({len(registry)}) from {config.strategy_dirs}:")
    for key in sorted(registry):
        cls = registry[key]
        grid = f"  grid: {cls.param_grid}" if cls.param_grid else ""
        print(f"  {key:22s} params: {cls.default_params}{grid}")
        if cls.description:
            print(f"  {'':22s} {cls.description}")

    datasets = data_mod.list_datasets(config.resolve_dirs(config.data_dirs))
    print(f"\ndatasets ({len(datasets)}) from {config.data_dirs}:")
    for name in sorted(datasets):
        print(f"  {name}")
    if not datasets:
        print("  (none — drop a CSV in data/ or run scripts/fetch_data.py)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
