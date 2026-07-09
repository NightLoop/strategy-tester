"""Self-contained HTML report generation.

One HTML file, zero external requests: uPlot (vendored, MIT), the report CSS/JS,
and the run data are all inlined. Charts are interactive (crosshair tooltip,
drag-zoom, double-click reset, legend toggles, log scale, light/dark theme);
every charted number is also present in the tables, so nothing is hover-only.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import math
from importlib import resources
from pathlib import Path

import numpy as np

from strategy_tester.metrics import METRIC_INFO
from strategy_tester.runner import DatasetRun, RunResult, StrategyRun
from strategy_tester.splits import PERIOD_LABELS

#: Columns of the per-period comparison table, in display order.
TABLE_METRICS = [
    "total_return_pct",
    "cagr_pct",
    "sharpe",
    "sortino",
    "volatility_pct",
    "max_drawdown_pct",
    "calmar",
    "exposure_pct",
    "n_trades",
    "win_rate_pct",
    "profit_factor",
    "avg_trade_pct",
]

#: Metrics whose sign is colored (green positive / red negative).
SIGNED_METRICS = {"total_return_pct", "cagr_pct", "avg_trade_pct", "sharpe", "sortino"}

_DECIMALS = {"n_trades": 0, "avg_bars_held": 0}


def _asset(name: str) -> str:
    return (resources.files(__package__) / "assets" / name).read_text(encoding="utf-8")


def build_report(result: RunResult, output_dir: str | Path | None = None) -> Path:
    """Render the report; returns the path of the written HTML file."""
    cfg = result.config
    out_dir = Path(output_dir) if output_dir else Path(cfg.report.output_dir)
    if not out_dir.is_absolute():
        base = cfg.config_path.parent if cfg.config_path else Path.cwd()
        out_dir = base / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    created = dt.datetime.now()
    page = _asset("template.html")
    page = page.replace("__TITLE__", "Strategy Tester — Backtest Report")
    page = page.replace("__UPLOT_CSS__", _asset("uPlot.min.css"))
    page = page.replace("__REPORT_CSS__", _asset("report.css"))
    page = page.replace("__RUN_META__", _run_meta(result, created))
    page = page.replace("__NOTES__", _render_notes(result.notes))
    page = page.replace("__SECTIONS__", "".join(
        _render_dataset(ds, i, result) for i, ds in enumerate(result.dataset_runs)
    ))
    page = page.replace("__METHODOLOGY__", _render_methodology(result))
    page = page.replace("__DATA_JSON__", _data_json(result))
    page = page.replace("__UPLOT_JS__", _asset("uPlot.iife.min.js"))
    page = page.replace("__REPORT_JS__", _asset("report.js"))

    path = out_dir / f"report_{created.strftime('%Y%m%d_%H%M%S')}.html"
    path.write_text(page, encoding="utf-8")
    (out_dir / "report_latest.html").write_text(page, encoding="utf-8")
    return path


# --------------------------------------------------------------- data blob
def _slot_map(result: RunResult) -> dict[str, int | str]:
    """Stable color slots: same strategy label -> same color in every section."""
    slots: dict[str, int | str] = {}
    n = 0
    for ds in result.dataset_runs:
        for run in ds.strategy_runs:
            if run.label in slots:
                continue
            if run.is_benchmark:
                slots[run.label] = "bench"
            else:
                slots[run.label] = n
                n += 1
    return slots


def _data_json(result: RunResult) -> str:
    slots = _slot_map(result)
    datasets = []
    for ds in result.dataset_runs:
        # Unit-safe epoch seconds (pandas may back the index with s/ms/us/ns).
        epoch = (ds.df.index - np.datetime64(0, "s")) // np.timedelta64(1, "s")
        x = [int(v) for v in epoch]
        step = float(np.median(np.diff(x))) if len(x) > 1 else 86400.0
        series = []
        for run in ds.strategy_runs:
            eq = run.result.equity.to_numpy() / run.result.config.initial_capital * 100.0
            eq = np.maximum(eq, 1e-6)  # keep log scale legal even after a bust
            peak = np.maximum.accumulate(eq)
            dd = (eq / peak - 1.0) * 100.0
            series.append(
                {
                    "label": run.label,
                    "bench": run.is_benchmark,
                    "slot": slots[run.label],
                    "equity": [round(float(v), 4) for v in eq],
                    "dd": [round(float(v), 3) for v in dd],
                }
            )
        datasets.append(
            {
                "name": ds.name,
                "x": x,
                "withTime": step < 86400.0,
                "periods": [
                    {
                        "name": p.name,
                        "label": p.label,
                        "startTs": int(p.start_time.timestamp()),
                        "endTs": int(p.end_time.timestamp()),
                    }
                    for p in ds.periods
                ],
                "series": series,
            }
        )
    blob = json.dumps({"datasets": datasets}, separators=(",", ":"), allow_nan=False)
    return blob.replace("</", "<\\/")


# ------------------------------------------------------------- HTML pieces
def _e(text) -> str:
    return html.escape(str(text), quote=True)


def _fmt(v, metric: str | None = None) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "—"
    nd = _DECIMALS.get(metric or "", 2)
    return f"{v:,.{nd}f}"


def _cell(value: float, metric: str, *, best: bool = False) -> str:
    classes = []
    if best:
        classes.append("best")
    if metric in SIGNED_METRICS and value is not None and not (isinstance(value, float) and math.isnan(value)):
        if value > 0:
            classes.append("pos")
        elif value < 0:
            classes.append("neg")
    cls = f' class="{" ".join(classes)}"' if classes else ""
    return f"<td{cls}>{_fmt(value, metric)}</td>"


def _run_meta(result: RunResult, created: dt.datetime) -> str:
    eng = result.config.engine
    fills = {"close": "close of signal bar", "next_open": "next bar open"}
    parts = [
        created.strftime("%Y-%m-%d %H:%M"),
        f"fees {eng.fee_pct:g}% + slippage {eng.slippage_pct:g}% per side",
        f"fills at {fills.get(eng.fill, eng.fill)}",
        f"max leverage {eng.max_leverage:g}",
        "shorts allowed" if eng.allow_short else "long only",
    ]
    return _e(" · ".join(parts))


def _render_notes(notes: list[str]) -> str:
    if not notes:
        return ""
    items = "".join(f"<li>{_e(n)}</li>" for n in notes)
    return f'<div class="notes"><div class="card"><h3>Notes</h3><ul>{items}</ul></div></div>'


def _render_dataset(ds: DatasetRun, i: int, result: RunResult) -> str:
    first, last = ds.df.index[0], ds.df.index[-1]
    head = (
        f'<div class="ds-head"><h2>{_e(ds.name)}</h2>'
        f'<span class="meta">{len(ds.df):,} bars · {first.date()} → {last.date()} · '
        f"~{ds.periods_per_year:.0f} bars/year</span></div>"
    )

    strip = '<div class="period-strip">'
    total = sum(p.n_bars for p in ds.periods)
    for p in ds.periods:
        pct = p.n_bars / total * 100.0
        strip += (
            f'<div class="seg p-{_e(p.name)}" style="flex:{p.n_bars} 1 0" '
            f'title="{_e(p.label)}: {p.start_time.date()} → {p.end_time.date()} ({p.n_bars} bars)">'
            f"{_e(p.label)}<span class=\"dates\">{p.start_time.date()} → {p.end_time.date()} · {pct:.0f}%</span></div>"
        )
    strip += "</div>"

    highlight = _render_highlight(ds)

    charts = (
        '<div class="card"><h3>Equity <span class="sub">indexed to 100 at the first bar · '
        "drag to zoom, double-click to reset</span></h3>"
        '<div class="chart-tools"><div class="legend"></div>'
        '<button type="button" class="scale-toggle">Log scale</button></div>'
        '<div class="chart chart-eq"></div></div>'
        '<div class="card"><h3>Drawdown <span class="sub">from running peak, full run</span></h3>'
        '<div class="chart chart-dd"></div></div>'
    )

    robustness = _render_robustness(ds)
    comparison = _render_comparison(ds)
    secs = (ds.df.index - np.datetime64(0, "s")) // np.timedelta64(1, "s")
    step = float(np.median(np.diff(secs))) if len(ds.df) > 1 else 0.0
    with_time = 0 < step < 86400
    details = "".join(
        _render_strategy_detail(run, ds, result, with_time) for run in ds.strategy_runs
    )

    return (
        f'<section class="dataset" id="dataset-{i}">'
        f"{head}{strip}{highlight}{charts}{robustness}{comparison}"
        f"<h4>Per-strategy detail</h4>{details}</section>"
    )


def _render_highlight(ds: DatasetRun) -> str:
    scored = [
        (run, run.period_metrics.get("oos", {}).get("sharpe", math.nan))
        for run in ds.strategy_runs
        if not run.is_benchmark
    ]
    scored = [(r, s) for r, s in scored if s is not None and not math.isnan(s)]
    if not scored:
        return ""
    best, sharpe = max(scored, key=lambda t: t[1])
    return (
        f'<p class="ds-highlight">Best out-of-sample Sharpe: <strong>{_e(best.label)}</strong> '
        f"({sharpe:.2f})</p>"
    )


def _render_robustness(ds: DatasetRun) -> str:
    period_names = [p.name for p in ds.periods]
    head = "".join(f"<th>{_e(PERIOD_LABELS.get(n, n))}</th>" for n in period_names)
    rows = []
    for run in ds.strategy_runs:
        cells = ""
        for n in period_names:
            v = run.period_metrics[n].get("sharpe", math.nan)
            cells += _cell(v, "sharpe")
        train = run.period_metrics.get("train", {}).get("sharpe", math.nan)
        oos = run.period_metrics.get("oos", {}).get("sharpe", math.nan)
        if train and not math.isnan(train) and train > 0 and not math.isnan(oos):
            retention = f"{oos / train * 100.0:,.0f}%"
        else:
            retention = "—"
        cls = ' class="bench"' if run.is_benchmark else ""
        rows.append(
            f"<tr{cls}><td>{_swatch(run)}{_e(run.label)}</td>{cells}<td>{retention}</td></tr>"
        )
    return (
        '<div class="card"><h3>Sharpe by period <span class="sub">retention = OOS ÷ train — '
        "how much of the in-sample edge survives out of sample</span></h3>"
        '<div class="table-wrap"><table class="metrics">'
        f'<thead><tr><th>Strategy</th>{head}<th>OOS retention</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div></div>"
    )


def _swatch(run: StrategyRun) -> str:
    var = "--bench" if run.is_benchmark else None
    return f'<span class="swatch-cell" data-label="{_e(run.label)}"{_swatch_style(var)}></span>'


def _swatch_style(var: str | None) -> str:
    # Non-benchmark swatch colors are assigned by JS (slot order isn't known
    # per-row at render time without duplicating the logic — it is, but keep
    # one source of truth). Benchmark is fixed.
    return f' style="background:var({var})"' if var else ""


def _render_comparison(ds: DatasetRun) -> str:
    tabs, panels = [], []
    period_names = [p.name for p in ds.periods] + ["full"]
    for j, name in enumerate(period_names):
        label = "Full run" if name == "full" else PERIOD_LABELS.get(name, name)
        active = " active" if j == 0 else ""
        tabs.append(f'<button type="button" data-tab="{_e(name)}" class="{active.strip()}">{_e(label)}</button>')
        panels.append(
            f'<div class="tabpanel{active}" data-tab="{_e(name)}">{_comparison_table(ds, name)}</div>'
        )
    return (
        '<div class="card"><h3>Metrics by period</h3>'
        f'<div class="tabs">{"".join(tabs)}</div>{"".join(panels)}</div>'
    )


def _comparison_table(ds: DatasetRun, period_name: str) -> str:
    def metrics_of(run: StrategyRun) -> dict:
        return run.full_metrics if period_name == "full" else run.period_metrics[period_name]

    best: dict[str, float] = {}
    for m in TABLE_METRICS:
        _, higher_better = METRIC_INFO[m]
        if higher_better is None:
            continue
        vals = [
            metrics_of(r).get(m)
            for r in ds.strategy_runs
            if not r.is_benchmark
        ]
        vals = [v for v in vals if v is not None and not math.isnan(v)]
        if vals:
            best[m] = max(vals) if higher_better else min(vals)

    head = "".join(f"<th>{_e(METRIC_INFO[m][0])}</th>" for m in TABLE_METRICS)
    rows = []
    for run in ds.strategy_runs:
        mvals = metrics_of(run)
        cells = "".join(
            _cell(
                mvals.get(m),
                m,
                best=(not run.is_benchmark and m in best and mvals.get(m) is not None
                      and not math.isnan(mvals[m]) and math.isclose(mvals[m], best[m], rel_tol=1e-12, abs_tol=1e-12)),
            )
            for m in TABLE_METRICS
        )
        cls = ' class="bench"' if run.is_benchmark else ""
        rows.append(f"<tr{cls}><td>{_swatch(run)}{_e(run.label)}</td>{cells}</tr>")
    return (
        '<div class="table-wrap"><table class="metrics">'
        f"<thead><tr><th>Strategy</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _render_strategy_detail(
    run: StrategyRun, ds: DatasetRun, result: RunResult, with_time: bool
) -> str:
    def ts(value) -> str:
        s = str(value)
        return s[:16] if with_time else s[:10]

    desc = f'<span class="desc">{_e(run.description)}</span>' if run.description else ""
    params = (
        f'<p class="params-line">Parameters: <code>{_e(json.dumps(run.params))}</code>'
        + (
            f" — optimized on the train period (objective: {_e(run.optimization.objective)}, "
            f"{run.optimization.n_combinations} combinations)"
            if run.optimization
            else ""
        )
        + "</p>"
    )

    opt_html = ""
    if run.optimization and run.optimization.table:
        top = run.optimization.table[:8]
        rows = "".join(
            f"<tr><td>{_e(json.dumps(r['params']))}</td>"
            f"<td>{_fmt(None if r['objective_value'] == -math.inf else r['objective_value'])}</td>"
            f"<td>{_fmt(r['train_total_return_pct'])}</td>"
            f"<td>{_fmt(r['train_sharpe'])}</td>"
            f"<td>{_fmt(r['train_max_drawdown_pct'])}</td>"
            f"<td>{_fmt(r['train_n_trades'], 'n_trades')}</td></tr>"
            for r in top
        )
        opt_html = (
            f"<h4>Optimization — top {len(top)} of {run.optimization.n_combinations} "
            f"(train period only)</h4>"
            '<div class="table-wrap"><table class="metrics">'
            f"<thead><tr><th>Params</th><th>{_e(run.optimization.objective)}</th>"
            "<th>Train return %</th><th>Train Sharpe</th><th>Train max DD %</th><th>Trades</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>"
        )

    trades = run.result.trades
    max_shown = result.config.report.max_trades_shown
    trades_html = "<p class='params-line'>No closed trades.</p>"
    if len(trades):
        shown = trades.tail(max_shown)
        rows = []
        for t in shown.itertuples():
            side = "long" if t.direction > 0 else "short"
            ret_cls = "pos" if t.return_pct > 0 else ("neg" if t.return_pct < 0 else "")
            rows.append(
                f"<tr><td>{_e(ts(t.entry_time))}</td><td>{_e(ts(t.exit_time))}</td>"
                f"<td>{side}{' (open)' if t.is_open else ''}</td>"
                f"<td>{_fmt(t.entry_price)}</td><td>{_fmt(t.exit_price)}</td>"
                f"<td>{t.bars_held}</td><td class='{ret_cls}'>{_fmt(t.return_pct)}</td></tr>"
            )
        more = (
            f"<p class='params-line'>Showing last {len(shown)} of {len(trades)} trades.</p>"
            if len(trades) > len(shown)
            else ""
        )
        trades_html = (
            '<div class="table-wrap"><table class="metrics">'
            "<thead><tr><th>Entry</th><th>Exit</th><th>Side</th><th>Entry px</th>"
            "<th>Exit px</th><th>Bars</th><th>Return %</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div>{more}"
        )

    return (
        f'<details class="strat"><summary>{_swatch(run)}{_e(run.label)}{desc}</summary>'
        f'<div class="body">{params}{opt_html}<h4>Trades</h4>{trades_html}</div></details>'
    )


def _render_methodology(result: RunResult) -> str:
    eng = result.config.engine
    fill_text = (
        "signals are decided on a bar's close and filled at that same close"
        if eng.fill == "close"
        else "signals are decided on a bar's close and filled at the next bar's open"
    )
    return (
        "<h2>Methodology</h2><ul>"
        f"<li>No lookahead: {fill_text}; the position only earns returns after the fill.</li>"
        f"<li>Costs: {eng.fee_pct:g}% fee + {eng.slippage_pct:g}% slippage per side, "
        "charged on every change in position (turnover).</li>"
        "<li>One continuous backtest runs over the full history; train / out-of-sample / "
        "forward periods partition the evaluation, not the simulation. Indicators never "
        "restart at a period boundary.</li>"
        "<li>Parameter optimization sees train-period metrics only. Out-of-sample and "
        "forward results use those frozen parameters — expect them to be worse than "
        "train; a large drop is the signature of overfitting.</li>"
        "<li>Trades are attributed to the period containing their entry. Trade returns "
        "assume unit position sizing; equity and all bar-level metrics use exact "
        "fractional positions.</li>"
        "<li>Sharpe/Sortino use annualized net returns with zero risk-free rate; "
        "annualization is inferred from the data's actual bar density.</li>"
        "</ul>"
        '<p>Built with <a href="https://github.com/leeoniya/uPlot">uPlot</a> (MIT, vendored).</p>'
    )
