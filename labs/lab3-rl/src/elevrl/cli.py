"""Command line entry point: eda, train, evaluate, experiments, report, demo."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from .config import Config, load_config
from .demo import serve
from .evaluate import evaluate_agent, write_json
from .experiments import run_experiments
from .logging_utils import setup_logging
from .report import build_eda, build_report
from .train import load_agent, train_agent


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default="configs/default.yaml", help="path to a YAML config")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="override a config value, e.g. --set train.episodes=3",
    )


def _overrides(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in args.set:
        key, _, value = item.partition("=")
        if not value:
            raise SystemExit(f"--set expects SECTION.KEY=VALUE, got {item!r}")
        out[key] = value
    return out


def _load(args: argparse.Namespace) -> Config:
    return load_config(Path(args.config), _overrides(args))


def _setup(cfg: Config, name: str) -> None:
    setup_logging(Path(cfg.output.out_dir) / f"{name}.log")


def _run(args: argparse.Namespace) -> int:
    cfg = _load(args)
    _setup(cfg, args.command or "elevrl")
    if args.command == "eda":
        build_eda(cfg)
    elif args.command == "train":
        kind = args.agent or cfg.agent.kind
        seed = cfg.train.seed if args.seed is None else args.seed
        train_agent(
            cfg,
            kind,
            seed,
            episodes=args.episodes,
            out_dir=cfg.output.out_dir / "runs" / f"{kind}_s{seed}",
        )
    elif args.command == "evaluate":
        kind = args.agent or cfg.agent.kind
        seed = cfg.train.seed if args.seed is None else args.seed
        checkpoint = (
            Path(args.checkpoint)
            if args.checkpoint
            else cfg.output.out_dir / "runs" / f"{kind}_s{seed}" / "agent.pt"
        )
        agent = load_agent(cfg, kind, checkpoint)
        evaluation = evaluate_agent(cfg, agent, kind, cfg.eval.seeds, cfg.eval.episodes)
        write_json(checkpoint.parent / "metrics.json", evaluation)
        for metric in ("return", "mean_wait", "p95_wait", "abandon_rate"):
            stats = evaluation["metrics"][metric]
            print(f"{metric:14s} {stats['mean']:9.3f}  [{stats['ci_low']:.3f}; {stats['ci_high']:.3f}]")
    elif args.command == "experiments":
        run_experiments(cfg, force=args.force)
    elif args.command == "report":
        build_report(cfg)
    elif args.command == "demo":
        serve(cfg)
    elif args.command in ("all", "smoke"):
        build_eda(cfg)
        run_experiments(cfg, force=args.force)
        build_report(cfg)
    else:  # pragma: no cover - argparse rejects unknown commands
        raise SystemExit(f"unknown command {args.command}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="elevrl", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("eda", "write the environment EDA page"),
        ("train", "train one agent for one seed"),
        ("evaluate", "evaluate a checkpoint on separate episodes"),
        ("experiments", "run baselines, seeds, ablations and stress tests"),
        ("report", "write the self-contained HTML report"),
        ("demo", "serve the playable browser demo"),
        ("all", "eda, experiments and report"),
        ("smoke", "same as all, meant for the smoke config"),
    ):
        command = sub.add_parser(name, help=help_text)
        _add_common(command)
        command.add_argument("--force", action="store_true", help="rerun finished runs")
        if name == "train":
            command.add_argument("--agent", default=None)
            command.add_argument("--seed", type=int, default=None)
            command.add_argument("--episodes", type=int, default=None)
        if name == "evaluate":
            command.add_argument("--agent", default=None)
            command.add_argument("--seed", type=int, default=None)
            command.add_argument("--checkpoint", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return _run(args)


if __name__ == "__main__":
    sys.exit(main())
