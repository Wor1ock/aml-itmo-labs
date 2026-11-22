"""Minimal self-contained HTML: inline CSS, base64 images, no CDN."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Iterable, Sequence

from ..viz.plots import embed

CSS = """
:root { --fg:#1d1d1f; --muted:#6b6b70; --line:#d8d8dc; --accent:#2f6fb3; --bg:#fbfbfd; }
* { box-sizing:border-box; }
body { margin:0 auto; max-width:1120px; padding:32px 24px 90px; color:var(--fg); background:var(--bg);
  font:15px/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
h1 { font-size:27px; margin:0 0 6px; letter-spacing:-0.2px; }
h2 { font-size:19px; margin:36px 0 10px; border-bottom:1px solid var(--line); padding-bottom:6px; }
h3 { font-size:16px; margin:22px 0 8px; }
p, li { color:var(--fg); }
ul { padding-left:22px; }
.meta { color:var(--muted); font-size:13px; margin-bottom:24px; }
.lead { color:var(--muted); font-size:14px; }
table { border-collapse:collapse; width:100%; margin:10px 0 18px; font-size:12.5px; background:#fff; }
th, td { border:1px solid var(--line); padding:5px 8px; text-align:right; }
th:first-child, td:first-child { text-align:left; }
thead th { background:#f4f6f9; font-weight:600; }
tbody tr:nth-child(even) { background:#fafbfc; }
figure { margin:14px 0 22px; }
figure img { width:100%; border:1px solid var(--line); background:#fff; }
figcaption { color:var(--muted); font-size:12px; margin-top:5px; }
code { background:#f1f3f7; padding:1px 5px; border-radius:3px; font-size:12.5px; }
pre { background:#f1f3f7; padding:12px 14px; overflow-x:auto; font-size:12.5px; border-radius:6px; }
.note { border-left:3px solid var(--accent); padding:8px 14px; background:#f4f8fd; margin:14px 0; }
.bad { border-left-color:#d1495b; background:#fdf4f5; }
.grid { display:grid; grid-template-columns:1fr 1fr; gap:18px; }
@media (max-width:820px) { .grid { grid-template-columns:1fr; } }
.small { font-size:12.5px; color:var(--muted); }
"""


def esc(value: object) -> str:
    return html.escape(str(value))


def table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    head = "".join(f"<th>{esc(header)}</th>" for header in headers)
    body = []
    for row in rows:
        cells = "".join(f"<td>{esc(cell)}</td>" for cell in row)
        body.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def figure(path: Path, caption: str) -> str:
    return (
        f'<figure><img src="{embed(path)}" alt="{esc(caption)}">'
        f"<figcaption>{esc(caption)}</figcaption></figure>"
    )


def gif_figure(path: Path, caption: str) -> str:
    return figure(path, caption)


def section(title: str, *blocks: str) -> str:
    return f"<h2>{esc(title)}</h2>" + "".join(blocks)


def page(title: str, subtitle: str, blocks: Iterable[str]) -> str:
    body = "".join(blocks)
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title><style>{CSS}</style></head><body>
<h1>{esc(title)}</h1><div class="meta">{esc(subtitle)}</div>{body}</body></html>"""


def fmt_ci(stats: dict[str, float], digits: int = 1) -> str:
    return (
        f"{stats['mean']:.{digits}f} "
        f"[{stats['ci_low']:.{digits}f}; {stats['ci_high']:.{digits}f}]"
    )


def fmt_mean(stats: dict[str, float], digits: int = 1) -> str:
    return f"{stats['mean']:.{digits}f}"
