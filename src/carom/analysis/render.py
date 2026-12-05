"""Replay rendering with Pillow (same palette and coordinates as the web client)."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import math
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from carom.env.arena import TankArena
from carom.env.config import EnvConfig
from carom.eval.controllers import Controller

PALETTE = {"floor": (25, 29, 35), "grid": (35, 40, 49), "wall": (58, 67, 80),
           "wall_top": (86, 96, 110), "human": (46, 196, 182), "agent": (255, 140, 66),
           "shell": (244, 241, 232), "fog": (6, 8, 11, 158), "zone": (255, 77, 94, 34)}
G = 16  # map size in cells


def _los(walls: list[list[int]], ax: float, ay: float, bx: float, by: float) -> bool:
    """Line of sight from (ax, ay) to (bx, by): no wall cell at points sampled every 0.25 m."""
    n = max(1, math.ceil(math.hypot(bx - ax, by - ay) / 0.25))
    for i in range(1, n):
        x, y = ax + (bx - ax) * i / n, ay + (by - ay) * i / n
        if walls[min(G - 1, int(x))][min(G - 1, int(y))]:
            return False
    return True


def _hidden_cells(walls: list[list[int]], x: float, y: float) -> list[tuple[int, int]]:
    """The open cells (ix, iy) whose centre has no line of sight from (x, y), in grid order."""
    cells = []
    for ix in range(G):
        for iy in range(G):
            if not walls[ix][iy] and not _los(walls, x, y, ix + 0.5, iy + 0.5):
                cells.append((ix, iy))
    return cells


def _draw_tank(draw: ImageDraw.ImageDraw, tank: dict[str, Any], x: float, y: float, c: float,
               color: tuple[int, ...]) -> None:
    """Draw one tank centred on pixel (x, y), ``c`` pixels per cell: hull, then turret and cap."""
    r = 0.35 * c
    corners = [(-r, -0.62 * r), (r, -0.62 * r), (r, 0.62 * r), (-r, 0.62 * r)]
    h = tank["heading"]
    pts = []
    for u, v in corners:
        # rotate the hull corner by the heading h (image y points down)
        pts.append((x + u * math.cos(h) - v * math.sin(h),
                    y - (u * math.sin(h) + v * math.cos(h))))
    draw.polygon(pts, fill=color)
    tx = x + 1.35 * r * math.cos(tank["turret"])
    ty = y - 1.35 * r * math.sin(tank["turret"])
    draw.line([(x, y), (tx, ty)], fill=(233, 237, 242), width=max(2, int(c * 0.09)))
    draw.ellipse([x - 0.4 * r, y - 0.4 * r, x + 0.4 * r, y + 0.4 * r], fill=(233, 237, 242))


def render_frame(
    state: dict[str, Any],
    size: int = 512,
    fog_for: int | None = None,
    show_lidar: bool = False,
    zone_half: float | None = None,
) -> Image.Image:
    """Draw one ``render_state`` snapshot; ``fog_for`` dims cells that tank cannot see."""
    c = size / G  # pixels per cell

    def px(x: float, y: float) -> tuple[float, float]:
        """World (x, y) in metres -> image pixel (world y is up, image y is down)."""
        return (x * c, (G - y) * c)

    img = Image.new("RGBA", (size, size), PALETTE["floor"])
    draw = ImageDraw.Draw(img, "RGBA")
    for i in range(G + 1):
        draw.line([(i * c, 0), (i * c, size)], fill=PALETTE["grid"])
        draw.line([(0, i * c), (size, i * c)], fill=PALETTE["grid"])
    walls = state["walls"]
    for ix in range(G):
        for iy in range(G):
            if walls[ix][iy]:
                x0, y0 = px(ix, iy + 1)
                draw.rectangle([x0, y0, x0 + c, y0 + c], fill=PALETTE["wall"])
                draw.rectangle([x0, y0, x0 + c, y0 + max(2, c * 0.12)], fill=PALETTE["wall_top"])
    if zone_half is not None and zone_half < G / 2:
        lo, hi = G / 2 - zone_half, G / 2 + zone_half
        overlay = Image.new("RGBA", img.size, PALETTE["zone"])
        mask = Image.new("L", img.size, 255)
        x0, y0 = px(lo, hi)  # top-left corner of the safe zone
        x1, y1 = px(hi, lo)  # bottom-right corner
        ImageDraw.Draw(mask).rectangle([x0, y0, x1, y1], fill=0)
        img.paste(overlay, (0, 0), mask)
    tanks = state["tanks"]
    if fog_for is not None:
        me = tanks[fog_for]["pos"]
        for ix, iy in _hidden_cells(walls, me[0], me[1]):
            x0, y0 = px(ix, iy + 1)
            draw.rectangle([x0, y0, x0 + c, y0 + c], fill=PALETTE["fog"])
    if show_lidar and state.get("lidar"):
        a = tanks[1]
        for k, d in enumerate(state["lidar"]):
            ang = a["heading"] + 2 * math.pi * k / len(state["lidar"])
            end = (a["pos"][0] + 10 * d * math.cos(ang), a["pos"][1] + 10 * d * math.sin(ang))
            draw.line([px(*a["pos"]), px(*end)], fill=(255, 140, 66, 80))
    for s in state["shells"]:
        x, y = px(*s["pos"])
        r = c * 0.1
        draw.ellipse([x - r, y - r, x + r, y + r], fill=PALETTE["shell"])
    for k, t in enumerate(tanks):
        hidden = fog_for is not None and k != fog_for and not state.get("visible", True)
        if not t["alive"] or hidden:
            continue
        color = PALETTE["human"] if k == 0 else PALETTE["agent"]
        x, y = px(*t["pos"])
        _draw_tank(draw, t, x, y, c, color)
    return img.convert("RGB")


@torch.no_grad()
def record_episode(
    a: Controller, b: Controller, map_grid: torch.Tensor, cfg: EnvConfig, seed: int,
    max_steps: int = 900,
) -> list[dict[str, Any]]:
    """Play one game and return a ``render_state`` per step (plus lidar and zone)."""
    arena = TankArena(cfg, map_grid.unsqueeze(0), 1, "cpu", seed=seed)
    obs, priv = arena.reset()
    starts = torch.ones(1, dtype=torch.bool)
    frames = []
    lay = arena.layout
    for _ in range(max_steps):
        state = arena.render_state(0)
        state["lidar"] = obs[0, 1, lay.lidar][0::2].tolist()
        state["zone"] = float(arena.zone_half()[0])
        frames.append(state)
        acts = [a.act(arena, 0, obs[:, 0], priv[:, 0], starts),
                b.act(arena, 1, obs[:, 1], priv[:, 1], starts)]
        step = arena.step(torch.stack(acts, dim=1))
        obs, priv, starts = step.obs, step.priv, step.done
        if bool(step.done[0]):
            break
    return frames


def save_video(frames: list[Image.Image], path: Path, fps: int = 15) -> None:
    """Write frames as GIF or MP4 (by suffix)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = []
    for frame in frames:
        arrays.append(np.asarray(frame))
    if path.suffix == ".gif":
        imageio.mimsave(path, arrays, duration=1000 / fps, loop=0)  # type: ignore[arg-type]
    else:
        imageio.mimsave(path, arrays, fps=fps, codec="libx264", quality=7,  # type: ignore[arg-type]
                        macro_block_size=8)
