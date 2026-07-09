"""Strategy base class and auto-discovery.

A strategy is a Python class in the ``strategies/`` directory:

.. code-block:: python

    from strategy_tester import Strategy

    class SmaCross(Strategy):
        name = "sma_cross"
        default_params = {"fast": 20, "slow": 100}
        param_grid = {"fast": [10, 20, 50], "slow": [100, 200]}

        def generate_signals(self, data):
            fast = data["close"].rolling(self.params["fast"]).mean()
            slow = data["close"].rolling(self.params["slow"]).mean()
            return (fast > slow).astype(float)  # 1 = long, 0 = flat

``generate_signals`` returns the *target position* per bar as a fraction of
equity: ``+1`` fully long, ``-1`` fully short, ``0`` flat, fractional values
for partial sizing. The engine applies the execution delay — signals are
treated as decided on the bar's close, so use only information available up
to and including the current bar. NaNs (e.g. during indicator warmup) are
treated as flat.

Files whose name starts with ``_`` are skipped by discovery (use that for
templates and helpers).
"""

from __future__ import annotations

import importlib.util
import inspect
import re
import sys
from pathlib import Path

import pandas as pd


class StrategyError(Exception):
    """Raised for strategy definition/discovery problems."""


class Strategy:
    """Base class for all strategies."""

    #: Unique key used in configs and reports. Defaults to the snake_cased
    #: class name if left as None.
    name: str | None = None

    #: One-line human description shown in reports.
    description: str = ""

    #: Default parameter values; overridable per-run from the config.
    default_params: dict = {}

    #: Optional search space for optimization: {param: [candidate, ...]}.
    #: Used when a run enables ``optimize`` without an explicit grid.
    param_grid: dict = {}

    def __init__(self, **params):
        unknown = set(params) - set(self.default_params)
        if unknown and self.default_params:
            raise StrategyError(
                f"{self.key()}: unknown parameter(s) {sorted(unknown)}; "
                f"declared parameters are {sorted(self.default_params)}"
            )
        self.params = {**self.default_params, **params}

    # ------------------------------------------------------------------ API
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Return target position per bar (aligned to ``data.index``)."""
        raise NotImplementedError

    # ------------------------------------------------------------- plumbing
    @classmethod
    def key(cls) -> str:
        if cls.name:
            return str(cls.name)
        return re.sub(r"(?<!^)(?=[A-Z])", "_", cls.__name__).lower()

    def label(self) -> str:
        """Display label: key plus non-default params, e.g. ``sma_cross(fast=10)``."""
        diffs = {k: v for k, v in self.params.items() if self.default_params.get(k) != v}
        if not diffs:
            return self.key()
        inner = ", ".join(f"{k}={v}" for k, v in sorted(diffs.items()))
        return f"{self.key()}({inner})"

    def signals(self, data: pd.DataFrame) -> pd.Series:
        """Validated wrapper around :meth:`generate_signals`."""
        sig = self.generate_signals(data)
        if not isinstance(sig, pd.Series):
            raise StrategyError(
                f"{self.key()}: generate_signals must return a pandas Series, got {type(sig).__name__}"
            )
        if not sig.index.equals(data.index):
            sig = sig.reindex(data.index)
        sig = pd.to_numeric(sig, errors="coerce").astype("float64").fillna(0.0)
        return sig


def discover_strategies(dirs: list[Path]) -> dict[str, type[Strategy]]:
    """Import every ``*.py`` in ``dirs`` and collect Strategy subclasses.

    Returns {strategy_key: class}. Raises on import errors or duplicate keys
    so problems surface loudly instead of strategies silently vanishing.
    """
    registry: dict[str, type[Strategy]] = {}
    origins: dict[str, Path] = {}
    for d in dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        for path in sorted(d.glob("*.py")):
            if path.name.startswith("_"):
                continue
            for cls in _load_strategy_classes(path):
                key = cls.key()
                if key in registry and origins[key] != path:
                    raise StrategyError(
                        f"duplicate strategy name {key!r} in {path} and {origins[key]}"
                    )
                registry[key] = cls
                origins[key] = path
    return registry


def _load_strategy_classes(path: Path) -> list[type[Strategy]]:
    module_name = f"strategy_tester_user.{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise StrategyError(f"cannot import strategy file {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise StrategyError(f"error importing strategy file {path}: {exc}") from exc

    classes = []
    for _, obj in inspect.getmembers(module, inspect.isclass):
        if issubclass(obj, Strategy) and obj is not Strategy and obj.__module__ == module_name:
            classes.append(obj)
    return classes
