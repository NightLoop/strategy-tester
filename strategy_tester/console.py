"""Plain-text run summary for the terminal."""

from __future__ import annotations

import math

from strategy_tester.runner import DatasetRun, RunResult
from strategy_tester.splits import PERIOD_LABELS

_COLUMNS = [
    ("total_return_pct", "ret%", 9, 1),
    ("cagr_pct", "cagr%", 8, 1),
    ("sharpe", "sharpe", 7, 2),
    ("max_drawdown_pct", "maxDD%", 8, 1),
    ("n_trades", "trades", 7, 0),
    ("win_rate_pct", "win%", 6, 1),
    ("profit_factor", "pf", 6, 2),
]


def _num(v, nd: int, width: int) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "—".rjust(width)
    return f"{v:,.{nd}f}".rjust(width)


def render(result: RunResult) -> str:
    lines: list[str] = []
    for ds in result.dataset_runs:
        lines.extend(_render_dataset(ds))
        lines.append("")
    if result.notes:
        lines.append("notes:")
        lines.extend(f"  - {n}" for n in result.notes)
        lines.append("")
    return "\n".join(lines)


def _render_dataset(ds: DatasetRun) -> list[str]:
    first, last = ds.df.index[0], ds.df.index[-1]
    lines = [
        f"dataset {ds.name}  ({len(ds.df):,} bars, {first.date()} → {last.date()}, "
        f"~{ds.periods_per_year:.0f} bars/yr)"
    ]
    lines.append(
        "  splits: "
        + " | ".join(
            f"{p.name} {p.start_time.date()}→{p.end_time.date()} ({p.n_bars})" for p in ds.periods
        )
    )

    name_w = max([len(r.label) for r in ds.strategy_runs] + [8]) + 2
    header = "".join(title.rjust(width) for _, title, width, _ in _COLUMNS)

    for period in ds.periods:
        lines.append("")
        lines.append(f"  [{PERIOD_LABELS.get(period.name, period.name)}]")
        lines.append("  " + "strategy".ljust(name_w) + header)
        for run in ds.strategy_runs:
            m = run.period_metrics[period.name]
            label = run.label + ("*" if run.is_benchmark else "")
            row = "".join(_num(m.get(key), nd, width) for key, _, width, nd in _COLUMNS)
            lines.append("  " + label.ljust(name_w) + row)
    lines.append("")
    lines.append("  (* = benchmark; full metrics and charts are in the HTML report)")
    return lines
