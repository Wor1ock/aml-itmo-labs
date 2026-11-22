"""Rollout capture and a fast Pillow-rendered GIF of the building."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageFont

from ..config import Config
from ..env import ElevatorEnv

BG = (251, 251, 253)
LINE = (214, 214, 220)
TEXT = (40, 40, 44)
MUTED = (110, 110, 118)
CAR = (47, 111, 179)
CAR_LOADED = (194, 107, 42)
UP = (79, 157, 105)
DOWN = (209, 73, 91)


def run_frames(
    cfg: Config, act: Callable[[ElevatorEnv], int], seed: int, limit: int = 500
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    env = ElevatorEnv(cfg)
    env.reset(seed=seed)
    frames = [env.snapshot()]
    while env.decision is not None and len(frames) < limit:
        action = act(env)
        _, reward, terminated, truncated, _ = env.step(action)
        snapshot = env.snapshot()
        snapshot["action"] = action
        snapshot["step_reward"] = reward
        frames.append(snapshot)
        if terminated or truncated:
            break
    return frames, env.metrics()


def _font(size: int) -> Any:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def render_gif(cfg: Config, frames: list[dict[str, Any]], path: Path, max_frames: int = 140) -> Path:
    if not frames:
        raise ValueError("no frames to render")
    stride = max(1, len(frames) // max_frames)
    sampled = frames[::stride]
    width, height = 720, 760
    top, bottom = 70, 20
    floors = cfg.building.floors
    cars = cfg.building.cars
    fh = (height - top - bottom) / floors
    queue_x = 72
    car_left = 180
    car_area = width - car_left - 24
    car_w = (car_area - (cars - 1) * 14) / cars
    font = _font(15)
    small = _font(12)
    images: list[Image.Image] = []
    for frame in sampled:
        image = Image.new("RGB", (width, height), BG)
        draw = ImageDraw.Draw(image)
        day = max(1.0, frame["day_seconds"])
        minutes = int(7 * 60 + frame["t"] / day * 8 * 60)
        draw.text(
            (18, 14),
            f"{minutes // 60:02d}:{minutes % 60:02d}",
            fill=TEXT,
            font=_font(22),
        )
        draw.text(
            (110, 18),
            f"ждут {frame['waiting']}   обслужено {frame['served']}   ушли {frame['abandoned']}",
            fill=MUTED,
            font=font,
        )
        draw.text((width - 150, 18), f"return {frame['return']:.1f}", fill=MUTED, font=font)
        for floor in range(1, floors + 1):
            y = top + (floors - floor) * fh
            draw.line([(queue_x - 26, y), (width - 14, y)], fill=LINE, width=1)
            draw.text((14, y + fh / 2 - 7), f"{floor}", fill=MUTED, font=small)
            data = frame["floors"][floor - 1]
            for index in range(min(8, data["up"])):
                draw.ellipse(
                    [queue_x - 12 + index * 7, y + fh / 2 - 3, queue_x - 8 + index * 7, y + fh / 2 + 1],
                    fill=UP,
                )
            for index in range(min(8, data["down"])):
                draw.ellipse(
                    [queue_x - 12 + index * 7, y + fh / 2 + 3, queue_x - 8 + index * 7, y + fh / 2 + 7],
                    fill=DOWN,
                )
        for index, car in enumerate(frame["cars"]):
            x0 = car_left + index * (car_w + 14)
            y = top + (floors - car["floor"]) * fh
            color = CAR_LOADED if car["load"] else CAR
            draw.rounded_rectangle(
                [x0, y - fh * 0.34, x0 + car_w, y + fh * 0.34], radius=6, fill=color
            )
            label = f"{car['load']}/{car['capacity']}"
            draw.text((x0 + 8, y - 8), label, fill=(255, 255, 255), font=small)
            if car["doors"]:
                draw.rectangle([x0 + car_w - 12, y - 10, x0 + car_w - 4, y + 10], fill=BG)
            if car["direction"] > 0:
                draw.text((x0 + car_w / 2 - 3, y - fh * 0.50), "▲", fill=TEXT, font=small)
            elif car["direction"] < 0:
                draw.text((x0 + car_w / 2 - 3, y + fh * 0.36), "▼", fill=TEXT, font=small)
        draw.text(
            (18, height - 18),
            "очередь: ● вверх  ● вниз    машины: загрузка/ёмкость",
            fill=MUTED,
            font=small,
        )
        images.append(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=110,
        loop=0,
        optimize=True,
    )
    return path
