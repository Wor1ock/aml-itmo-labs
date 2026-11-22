"""One short run end to end: training, evaluation, artefacts, reports and demo HTTP."""

from __future__ import annotations

import dataclasses
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from elevrl.config import Config
from elevrl.demo.page import render_page
from elevrl.demo.server import Handler
from elevrl.experiments import run_experiments
from elevrl.report import build_eda, build_report
from elevrl.train import train_agent


def test_train_evaluate_report(tiny_config: Config) -> None:
    summary = run_experiments(tiny_config, force=True)
    root = tiny_config.output.out_dir
    assert (root / "summary.json").exists()
    assert summary["agents"]["tabular"]["metrics"]["return"]["n"] == 3
    assert summary["baselines"]["random"]["metrics"]["return"]["n"] == 3
    checkpoint = root / "runs" / "tabular_s0" / "agent.pt"
    assert checkpoint.exists()
    for name in ("history.json", "eval_curve.json", "run_meta.json", "config.yaml"):
        assert (checkpoint.parent / name).exists(), name
    eda = build_eda(tiny_config)
    assert eda.exists() and "Профиль нагрузки" in eda.read_text(encoding="utf-8")
    report = build_report(tiny_config)
    assert report.exists()
    html = report.read_text(encoding="utf-8")
    assert "data:image" in html
    assert "MDP" in html
    assert "ablation" in html.lower()


def test_dqn_trains_one_episode(tiny_config: Config, tmp_path: Path) -> None:
    cfg = dataclasses.replace(
        tiny_config, agent=dataclasses.replace(tiny_config.agent, kind="dqn")
    )
    result = train_agent(cfg, "dqn", 0, episodes=1, out_dir=tmp_path / "dqn", tag="dqn")
    assert result["steps"] > 0
    assert (tmp_path / "dqn" / "agent.pt").exists()
    meta = json.loads((tmp_path / "dqn" / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["agent"] == "dqn"


def test_demo_page_and_api(tiny_config: Config) -> None:
    page = render_page({"floors": 5, "cars": 2, "seed": 7})
    assert "canvas" in page and '"floors": 5' in page
    Handler.cfg = tiny_config
    Handler.agent = None
    Handler.agent_note = "test"
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    port = httpd.server_address[1]
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as response:
            html = response.read().decode("utf-8")
        assert "canvas" in html and "Диспетчер" in html
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/rollout?policy=collective&seed=0", timeout=10
        ) as response:
            data = json.loads(response.read())
        assert data["frames"] and data["meta"]["policy"] == "collective"
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/play/start",
            data=json.dumps({"seed": 0}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            started = json.loads(response.read())
        assert "token" in started and "reference" in started
    finally:
        httpd.shutdown()
        httpd.server_close()
