"""Render one duel to a GIF or MP4: ``carom-render --a <id> --b <id> --map test_id:3
--seed 0 --out videos/clips/name.mp4 [--fog-for 0] [--lidar]``.

Agents are ids from ``models/registry.json`` or the scripted bots random, chaser, sniper and
kiter. The duel runs under the rules the web app would pick for the pair.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import logging
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from carom.analysis.render import record_episode, render_frame, save_video
from carom.env.config import EnvConfig
from carom.env.maps import load_maps
from carom.web.model_cache import ModelCache, load_registry
from carom.web.server import game_config

logger = logging.getLogger(__name__)

BOTS = ("random", "chaser", "sniper", "kiter")


def parse_map(spec: str) -> tuple[str, int]:
    """``"test_id:3"`` -> ``("test_id", 3)``."""
    split, sep, idx = spec.partition(":")
    if not sep or not split or not idx.isdigit():
        raise ValueError(f"--map must look like test_id:3, got {spec!r}")
    return split, int(idx)


def load_entries(registry: Path) -> list[dict[str, Any]]:
    """Registry entries plus the scripted bots, which work without exported models."""
    entries = load_registry(registry) if Path(registry).exists() else []
    known = set()
    for e in entries:
        known.add(e["id"])
    bots = []  # the bots the registry does not list already
    for bot in BOTS:
        if bot not in known:
            bots.append({"id": bot, "kind": "scripted", "bot": bot})
    return entries + bots


def _close_controller(controller: object) -> None:
    """Call the controller's ``close()``, if it has one."""
    close = getattr(controller, "close", None)
    if close is not None:
        close()


def clip_frames(
    cache: ModelCache, a: str, b: str, grid: torch.Tensor, seed: int, max_steps: int,
    size: int, fog_for: int | None, lidar: bool,
) -> list[Image.Image]:
    """Play ``a`` (tank 0) against ``b`` (tank 1) on ``grid`` and draw every control step."""
    cfg = game_config(cache, [a, b], EnvConfig())
    ctrls = [cache.controller(a), cache.controller(b)]
    try:
        states = record_episode(ctrls[0], ctrls[1], grid, cfg, seed, max_steps)
    finally:
        for ctrl in ctrls:  # LLM programs run in a worker process
            _close_controller(ctrl)
    frames = []
    for state in states:
        frames.append(render_frame(state, size, fog_for, lidar, zone_half=state.get("zone")))
    return frames


def main(argv: list[str] | None = None) -> None:
    """Record one duel and save it as a clip."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True, help="tank 0 (teal): a registry id or a bot name")
    parser.add_argument("--b", required=True, help="tank 1 (orange): a registry id or a bot name")
    parser.add_argument("--registry", type=Path, default=Path("models/registry.json"))
    parser.add_argument("--map", default="test_id:0", help="split:index, e.g. test_ood:12")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="a .gif or .mp4 path")
    parser.add_argument("--fog-for", type=int, choices=(0, 1), default=None,
                        help="dim the cells this tank cannot see")
    parser.add_argument("--lidar", action="store_true", help="draw tank 1's lidar beams")
    parser.add_argument("--size", type=int, default=512, help="frame width and height in pixels")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--max-steps", type=int, default=900)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    # 1. the map, checked before any model is loaded
    try:
        split, idx = parse_map(args.map)
        maps = load_maps(split)
    except (KeyError, ValueError) as e:
        parser.error(f"--map {args.map!r}: {e}")
    if not 0 <= idx < len(maps):
        parser.error(f"--map index {idx} is out of range: {split} has {len(maps)} maps")
    # 2. the two agents
    cache = ModelCache(load_entries(args.registry), EnvConfig())
    for name in (args.a, args.b):
        if name not in cache.entries:
            parser.error(f"unknown agent {name!r}: not in {args.registry} and not one of {BOTS}")
    # 3. play the duel, draw every step and save the clip
    frames = clip_frames(cache, args.a, args.b, maps[idx], args.seed, args.max_steps,
                         args.size, args.fog_for, args.lidar)
    save_video(frames, args.out, args.fps)
    logger.info("%d frames -> %s", len(frames), args.out)


if __name__ == "__main__":
    main()
