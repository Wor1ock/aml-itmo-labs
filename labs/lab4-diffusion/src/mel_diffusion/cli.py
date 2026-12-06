from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from pathlib import Path

from .config import Config, load_config, resolve_device
from .data import load_cache, prepare_dataset
from .diffusion.schedule import make_schedule
from .evaluate import evaluate
from .report import build_report
from .sample import sample_artifacts
from .train import train, train_classifier
from .viz import plot_eda, plot_schedule

log = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mel-diffusion")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "train", "sample", "evaluate", "report", "all"):
        item = sub.add_parser(name)
        item.add_argument("--config", default="configs/default.yaml")
        item.add_argument("--override", action="append", default=[], help="nested key=value override")
        item.add_argument("--seed", type=int, default=None)
        item.add_argument("--device", default=None)
        item.add_argument("--force", action="store_true")
    return parser


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _prepare(cfg: Config, force: bool) -> None:
    data = prepare_dataset(cfg, force=force)
    out = Path(cfg.data.cache_dir) / cfg.data.cache_tag / "eda"
    plot_eda(cfg, data, out)
    schedule = make_schedule(cfg.diffusion)
    plot_schedule(schedule, out / "schedule.png")
    log.info("EDA written to %s", out)


def _seeds(cfg: Config, seed: int | None) -> list[int]:
    return [seed] if seed is not None else list(cfg.training.seeds)


def _run(command: str, cfg: Config, seed: int | None, force: bool) -> None:
    device = resolve_device(cfg.device)
    log.info("command=%s device=%s run=%s", command, device, cfg.run_name)
    if command == "prepare":
        _prepare(cfg, force)
    elif command == "train":
        for item in _seeds(cfg, seed):
            train(cfg, item, device, force=force)
    elif command == "sample":
        for item in _seeds(cfg, seed)[:1]:
            sample_artifacts(cfg, item, device, force=force)
    elif command == "evaluate":
        for item in _seeds(cfg, seed):
            evaluate(cfg, item, device, force=force)
    elif command == "report":
        path = build_report(cfg)
        log.info("report written to %s", path)
    elif command == "all":
        _prepare(cfg, False)
        seeds = _seeds(cfg, seed)
        for item in seeds:
            train(cfg, item, device, force=force)
        train_classifier(cfg, device, force=force)
        for item in seeds:
            evaluate(cfg, item, device, force=force)
        sample_artifacts(cfg, seeds[0], device, force=force)
        path = build_report(cfg)
        log.info("pipeline finished, report: %s", path)
    else:
        raise ValueError(f"unknown command: {command}")


def main(argv: list[str] | None = None) -> None:
    _setup_logging()
    args = _parser().parse_args(argv)
    cfg = load_config(args.config, args.override)
    if args.device is not None:
        cfg = dataclasses.replace(cfg, device=args.device)
    _run(args.command, cfg, args.seed, args.force)


if __name__ == "__main__":
    main(sys.argv[1:])
