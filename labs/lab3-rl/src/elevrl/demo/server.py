"""Local demo server: stdlib http.server, no extra dependency."""

from __future__ import annotations

import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from ..agents import make_agent
from ..config import Config
from ..env import ElevatorEnv
from ..logging_utils import get_logger
from ..policies import make_policy
from ..train import train_agent
from ..viz.rollout import run_frames
from .page import render_page

logger = get_logger()

SESSIONS: dict[str, dict[str, Any]] = {}
LOCK = threading.Lock()


def _checkpoint(cfg: Config) -> Path:
    return cfg.output.out_dir / "runs" / f"{cfg.agent.kind}_s0" / "agent.pt"


def _load_agent(cfg: Config) -> tuple[Any, str]:
    path = _checkpoint(cfg)
    env = ElevatorEnv(cfg)
    if not path.exists() and cfg.demo.train_if_missing:
        logger.info("demo checkpoint missing, training %s episodes", cfg.demo.bootstrap_episodes)
        train_agent(
            cfg,
            cfg.agent.kind,
            0,
            episodes=cfg.demo.bootstrap_episodes,
            out_dir=path.parent,
            tag=cfg.agent.kind,
        )
    if path.exists():
        agent = make_agent(cfg, env, cfg.agent.kind, 0)
        agent.load(path)
        return agent, f"обученный чекпоинт {path}"
    return None, "чекпоинт не найден — используется collective control"


def _action_fn(cfg: Config, agent: Any, policy: str) -> tuple[Any, str]:
    if policy == "agent" and agent is not None:
        return (
            lambda environment: int(agent.act(agent.encode(environment), explore=False)),
            "обученный агент",
        )
    fallback = "collective" if policy == "agent" else policy
    fn = make_policy(fallback, cfg.demo.seed)
    return fn, fallback


class Handler(BaseHTTPRequestHandler):
    cfg: Config
    agent: Any
    agent_note: str
    server_version = "elevrl-demo/0.1"

    def log_message(self, format: str, *args: object) -> None:
        logger.debug("http %s", format % args)

    def _send(self, status: int, payload: Any, content_type: str = "application/json") -> None:
        if isinstance(payload, (dict, list)):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        elif isinstance(payload, str):
            body = payload.encode("utf-8")
        else:
            body = payload
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _meta(self) -> dict[str, Any]:
        cfg = self.cfg
        return {
            "floors": cfg.building.floors,
            "cars": cfg.building.cars,
            "capacity": cfg.building.capacity,
            "day_seconds": cfg.demand.day_seconds,
            "allow_wait": cfg.sim.allow_wait,
            "seed": cfg.demo.seed,
            "agent": cfg.agent.kind,
            "checkpoint": str(_checkpoint(cfg)),
            "note": self.agent_note,
        }

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send(200, render_page(self._meta()), "text/html")
            return
        if parsed.path == "/api/health":
            self._send(200, {"ok": True})
            return
        if parsed.path == "/api/rollout":
            query = parse_qs(parsed.query)
            policy = (query.get("policy") or ["agent"])[0]
            seed = int((query.get("seed") or [str(self.cfg.demo.seed)])[0])
            act, label = _action_fn(self.cfg, self.agent, policy)
            frames, metrics = run_frames(
                self.cfg, act, seed, limit=self.cfg.demo.max_rollout_frames
            )
            note = f"{label}; seed {seed}; {self.agent_note}"
            self._send(
                200,
                {
                    "meta": {
                        **self._meta(),
                        "policy": label,
                        "note": note,
                        "metrics": metrics,
                    },
                    "frames": frames,
                },
            )
            return
        self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "invalid json"})
            return
        if self.path == "/api/play/start":
            seed = int(payload.get("seed", self.cfg.demo.seed))
            env = ElevatorEnv(self.cfg)
            env.reset(seed=seed)
            reference_act, _ = _action_fn(self.cfg, self.agent, "agent")
            reference_env = ElevatorEnv(self.cfg)
            reference_env.reset(seed=seed)
            while reference_env.decision is not None:
                _, _, terminated, truncated, _ = reference_env.step(reference_act(reference_env))
                if terminated or truncated:
                    break
            reference = reference_env.metrics()
            token = secrets.token_hex(8)
            reference_view = {
                "return": reference["return"],
                "mean_wait": reference["mean_wait"],
                "abandoned": reference["abandoned"],
                "stops": reference["stops"],
            }
            with LOCK:
                SESSIONS[token] = {"env": env, "started": time.time(), "reference": reference_view}
            self._send(
                200,
                {
                    "token": token,
                    "view": env.snapshot(),
                    "reference": reference_view,
                    "note": self.agent_note,
                },
            )
            return
        if self.path == "/api/play/act":
            token = str(payload.get("token", ""))
            with LOCK:
                session = SESSIONS.get(token)
            if session is None:
                self._send(404, {"error": "unknown session"})
                return
            env = session["env"]
            reference = session["reference"]
            action = int(payload.get("action", -1))
            if env.decision is None:
                self._send(400, {"error": "episode already finished"})
                return
            if not env.action_space.contains(action):
                self._send(400, {"error": f"action {action} outside {env.action_space}"})
                return
            _, _, terminated, truncated, _ = env.step(action)
            view = env.snapshot()
            if terminated or truncated:
                view.update(env.metrics())
                view["finished"] = True
                with LOCK:
                    SESSIONS.pop(token, None)
            self._send(
                200,
                {
                    "token": token,
                    "view": view,
                    "reference": reference,
                },
            )
            return
        self._send(404, {"error": "not found"})


def serve(cfg: Config) -> None:
    agent, note = _load_agent(cfg)
    Handler.cfg = cfg
    Handler.agent = agent
    Handler.agent_note = note
    httpd = ThreadingHTTPServer((cfg.demo.host, cfg.demo.port), Handler)
    logger.info("demo on http://%s:%d", "localhost" if cfg.demo.host == "0.0.0.0" else cfg.demo.host, cfg.demo.port)
    logger.info("agent: %s", note)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("stopping demo")
    finally:
        httpd.server_close()
