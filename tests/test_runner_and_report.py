import numpy as np
import pandas as pd
import pytest

from strategy_tester.config import ConfigError, parse_config
from strategy_tester.report import build_report
from strategy_tester.runner import RunError, run
from tests.conftest import make_ohlcv


@pytest.fixture
def project(tmp_path):
    """A miniature project: data dir with one CSV, strategies dir with two files."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    df = make_ohlcv(500, seed=8)
    df.reset_index(names="date").to_csv(data_dir / "demo.csv", index=False)

    strat_dir = tmp_path / "strategies"
    strat_dir.mkdir()
    (strat_dir / "hold.py").write_text(
        "import pandas as pd\n"
        "from strategy_tester import Strategy\n"
        "class Hold(Strategy):\n"
        "    name = 'buy_and_hold'\n"
        "    def generate_signals(self, data):\n"
        "        return pd.Series(1.0, index=data.index)\n"
    )
    (strat_dir / "ma.py").write_text(
        "import pandas as pd\n"
        "from strategy_tester import Strategy\n"
        "class Ma(Strategy):\n"
        "    name = 'ma'\n"
        "    default_params = {'n': 20}\n"
        "    param_grid = {'n': [10, 20, 40]}\n"
        "    def generate_signals(self, data):\n"
        "        return (data['close'] > data['close'].rolling(self.params['n']).mean()).astype(float)\n"
    )
    return tmp_path


def config_doc(**overrides):
    doc = {
        "data": {"datasets": ["demo"]},
        "splits": {"train": 0.6, "oos": 0.2, "forward": 0.2},
        "engine": {"fee_pct": 0.1},
        "strategies": [{"name": "buy_and_hold"}, {"name": "ma", "optimize": True}],
        "report": {"benchmark": "buy_and_hold"},
    }
    doc.update(overrides)
    return doc


def run_project(project, **overrides):
    cfg = parse_config(config_doc(**overrides), config_path=project / "config.yaml")
    return cfg, run(cfg)


def test_end_to_end_run(project):
    _, result = run_project(project)
    assert len(result.dataset_runs) == 1
    ds = result.dataset_runs[0]
    assert [p.name for p in ds.periods] == ["train", "oos", "forward"]
    labels = [r.label for r in ds.strategy_runs]
    assert labels == ["buy_and_hold", "ma"]

    bench = ds.strategy_runs[0]
    assert bench.is_benchmark
    ma = ds.strategy_runs[1]
    assert ma.optimization is not None
    assert set(ma.optimization.best_params) == {"n"}
    for p in ds.periods:
        assert "sharpe" in ma.period_metrics[p.name]

    # per-period returns concatenate exactly to the full run
    full = ma.result.net_returns
    concat = pd.concat([p.slice(ma.result.net_returns) for p in ds.periods])
    assert concat.equals(full)


def test_benchmark_synthesized_when_missing(project):
    cfg = parse_config(
        config_doc(strategies=[{"name": "ma"}]),
        config_path=project / "config.yaml",
    )
    result = run(cfg)
    labels = {r.label: r for r in result.dataset_runs[0].strategy_runs}
    assert "buy_and_hold" in labels
    assert labels["buy_and_hold"].is_benchmark


def test_unknown_strategy_message(project):
    cfg = parse_config(config_doc(strategies=[{"name": "nope"}]), config_path=project / "config.yaml")
    with pytest.raises(RunError, match="available"):
        run(cfg)


def test_unknown_dataset_message(project):
    cfg = parse_config(config_doc(data={"datasets": ["missing"]}), config_path=project / "config.yaml")
    with pytest.raises(RunError, match="missing"):
        run(cfg)


def test_report_builds(project):
    cfg, result = run_project(project)
    path = build_report(result)
    text = path.read_text()
    assert path.exists() and path.suffix == ".html"
    assert (project / "reports" / "report_latest.html").exists()
    assert "buy_and_hold" in text and '"ma"' in text
    assert "uPlot" in text
    assert "report-data" in text
    # data blob is valid JSON with the expected shape
    import json, re

    m = re.search(r'<script type="application/json" id="report-data">(.*?)</script>', text, re.S)
    blob = json.loads(m.group(1).replace("<\\/", "</"))
    ds = blob["datasets"][0]
    assert len(ds["x"]) == len(ds["series"][0]["equity"]) == 500
    assert ds["periods"][0]["name"] == "train"
    # x is unix seconds in a sane modern range
    assert 1.5e9 < ds["x"][0] < 2.5e9


def test_config_validation_errors():
    with pytest.raises(ConfigError, match="unknown key"):
        parse_config({"engine": {"bogus": 1}})
    with pytest.raises(ConfigError, match="duplicate strategy label"):
        parse_config({"strategies": [{"name": "a"}, {"name": "a"}]})
    with pytest.raises(ConfigError, match="objective"):
        parse_config({"strategies": [{"name": "a", "optimize": {"objective": "vibes"}}]})
    cfg = parse_config({"strategies": ["a", {"name": "a", "label": "a2", "optimize": True}]})
    assert cfg.strategies[1].optimize.enabled


def test_cli_list_and_run(project, capsys, monkeypatch):
    import yaml

    from strategy_tester.cli import main

    cfg_path = project / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(config_doc()))
    monkeypatch.chdir(project)

    assert main(["list", str(cfg_path)]) == 0
    out = capsys.readouterr().out
    assert "buy_and_hold" in out and "demo" in out

    assert main(["run", str(cfg_path), "-q"]) == 0
    out = capsys.readouterr().out
    assert "report:" in out
    assert (project / "reports" / "report_latest.html").exists()

    assert main(["run", str(project / "nope.yaml")]) == 2
    assert "error:" in capsys.readouterr().err
