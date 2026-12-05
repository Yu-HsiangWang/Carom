"""Arena v2 dodge test for lineup tanks (``eval/dodge2.py``): drill volleys of 1, 3 and 5
shells at each tank, alone, with the web dodge reflex, or with System 0; ``--oracle``
also counts the drills some maneuver could have escaped (``eval/oracle.py``).

``carom-dodge2 --registry registry.json --drills 256 --shields off,reflex,system0 --oracle
--out data/results/dodge_v2.json`` (results under ``off``, ``on`` = the reflex, ``system0``)
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import torch

from carom.agents.codegen.controller import CodeController
from carom.env.brawl_maps import BRAWL_MAP_PATH
from carom.env.maps import load_maps
from carom.eval.brawl_match import net_controller
from carom.eval.controllers import Controller
from carom.eval.dodge2 import SHIELDS, dodge_rate_v2, drill_escapes
from carom.web.model_cache import load_registry

logger = logging.getLogger(__name__)
# Result key per shield; "on" is the reflex, as in the Arena v2 stage files
RESULT_KEY = {"off": "off", "reflex": "on", "system0": "system0"}


def _controller(entry: dict[str, Any], n: int) -> Controller:
    """A fresh controller for a lineup entry (v1 networks play through the v2 adapter)."""
    if entry["kind"] == "net":
        return net_controller(entry["path"], entry["id"])
    if entry["kind"] == "code":
        return CodeController(Path(entry["path"]).read_text(), entry["id"], n)
    raise ValueError(f"{entry['id']}: {entry['kind']} tanks can't play Arena v2")


def _selected_entries(registry: list[dict[str, Any]], ids: str) -> list[dict[str, Any]]:
    """The registry entries named in the comma-separated ``ids`` (every entry when it is empty)."""
    wanted = []  # the --ids, if any
    for entry_id in ids.split(","):
        if entry_id:
            wanted.append(entry_id)
    entries = []
    for e in registry:
        if not wanted or e["id"] in wanted:
            entries.append(e)
    return entries


def _dodge_rates(entries: list[dict[str, Any]], modes: list[str], volleys: list[int],
                 maps: torch.Tensor, escapes: dict[int, torch.Tensor], drills: int,
                 seed: int) -> dict[str, Any]:
    """Drill every tank x dodge layer x volley size, each with a fresh controller.

    Args:
        entries: The lineup entries to test.
        modes: The dodge layers, among SHIELDS.
        volleys: The volley sizes (shells per drill).
        maps: Brawl maps the drills are played on.
        escapes: Volley size -> bool [drills]: the drills some maneuver could escape (empty
            without --oracle).
        drills: Drills per tank and volley size.
        seed: Seed of the drills (the same drills for every tank).

    Returns:
        Entry id -> its label and, per result key of RESULT_KEY, the rates per volley size.
    """
    results: dict[str, Any] = {}
    for e in entries:
        row: dict[str, Any] = {"label": e.get("label", e["id"])}
        for mode in modes:
            cell: dict[str, Any] = {}
            row[RESULT_KEY[mode]] = cell
            for v in volleys:
                t0 = time.time()
                ctrl = _controller(e, drills)
                rates = dodge_rate_v2(ctrl, maps, drills, seed, volley=v, shield=mode,
                                      escape=escapes.get(v))
                cell[str(v)] = rates
                logger.info("%s %s %d-shell: dodged %.1f%% of %d%s (%.0f s)", e["id"], mode, v,
                            100 * rates["dodge_rate"], rates["drills"],
                            f", {100 * rates['dodge_rate_escapable']:.1f}% of "
                            f"{rates['escapable']:.0f} escapable" if v in escapes else "",
                            time.time() - t0)
        results[e["id"]] = row
    return results


def main(argv: list[str] | None = None) -> None:
    """Run the drills and write the rates as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--ids", default="", help="comma-separated entry ids (default: every one)")
    parser.add_argument("--drills", type=int, default=256, help="drills per tank and volley size")
    parser.add_argument("--volleys", default="1,3,5")
    parser.add_argument("--reflex", choices=["off", "on", "both"], default="both")
    parser.add_argument("--shields", default="",
                        help="comma-separated dodge layers among off, reflex, system0 "
                             "(overrides --reflex)")
    parser.add_argument("--oracle", action="store_true",
                        help="also count the drills some two-phase maneuver could escape")
    parser.add_argument("--split", default="test_id", help="brawl map split")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    # 1. the tanks, the volley sizes and the dodge layers to test
    registry = load_registry(args.registry)  # paths relative to the registry's folder
    entries = _selected_entries(registry, args.ids)
    volleys = []
    for size in args.volleys.split(","):
        volleys.append(int(size))
    if args.shields:
        modes = args.shields.split(",")
        bad = []
        for mode in modes:
            if mode not in SHIELDS:
                bad.append(mode)
        if bad:
            parser.error(f"unknown --shields {bad}; choose among {SHIELDS}")
    else:
        modes = {"both": ["off", "reflex"], "on": ["reflex"], "off": ["off"]}[args.reflex]
    maps = load_maps(args.split, path=BRAWL_MAP_PATH)
    # 2. with --oracle: which drills some maneuver could have escaped at all
    escapes = {}  # volley size -> bool [drills]: the escapable drills
    if args.oracle:
        for v in volleys:
            escapes[v] = drill_escapes(maps, args.drills, args.seed, v)
    for v, esc in escapes.items():
        logger.info("oracle %d-shell: %d drills escapable", v, int(esc.sum()))
    # 3. every tank x dodge layer x volley size, each with a fresh controller
    results = _dodge_rates(entries, modes, volleys, maps, escapes, args.drills, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"drills": args.drills, "split": args.split, "seed": args.seed,
                               "results": results}
    if escapes:
        escapable = {}  # volley size -> how many drills some maneuver could escape
        for v, esc in escapes.items():
            escapable[str(v)] = float(esc.sum())
        payload["escapable"] = escapable
    args.out.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
