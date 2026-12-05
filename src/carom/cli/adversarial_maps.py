"""Adversarial-map search: ``carom-adversarial-maps <stage> ...`` (docs/adversarial_maps.md).

- ``search``     evolve the worst map for one policy, then re-score it with fresh games;
- ``transfer``   every policy on every policy's found map;
- ``report``     merge the per-policy files and the transfer matrix into adversarial_maps.json,
                 and write each found map in the map editor's file format;
- ``export-app`` add self-play policies to a copy of the app's registry, so the web app can show
                 them on their adversarial maps
                 (``carom-web --registry models/registry_adversarial_maps.json``).

A map's score is the policy's mean score against the scripted bots on it (win 1, draw 1/2), so
lower is worse for the policy. ``scripts/adversarial_maps.sh`` runs the stages, e.g.
``carom-adversarial-maps search --victim runs/E1_pfsp_s0_<stamp>/final.pt``.
"""
# AI-generated with Claude (Claude Opus 5.5, Claude app) for Yu-Hsiang (Vito) Wang;
# later edits with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import glob
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from carom.env.config import EnvConfig
from carom.env.maps import load_maps, wall_fraction
from carom.eval.advmaps import BOTS, SearchConfig, fresh_score, search, transfer_matrix
from carom.eval.hardening import victim_key, write_json
from carom.eval.tournament import ControllerFactory
from carom.web.custom_map import encode_grid

logger = logging.getLogger(__name__)
R = "data/results"  # default folder of the results


def _device(name: str | None) -> str:
    """The requested device, else CUDA when available, else the CPU."""
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _agent(ckpt: str) -> dict[str, Any]:
    """A tournament entry for the policy in ``ckpt``, named by its victim key."""
    return {"id": victim_key(ckpt), "kind": "net", "path": ckpt}


def _victim(result: dict[str, Any]) -> str:
    """Sort key: the victim key of a per-policy search file."""
    return result["victim"]


def _largest_drop_first(row: dict[str, Any]) -> float:
    """Sort key: minus a report row's score drop, so the most hurt policy comes first."""
    return -row["drop"]


def _expand(patterns: list[str]) -> list[str]:
    """Shell-style globs (also when the shell passed them through unexpanded)."""
    out: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if matches:
            out += matches
        elif Path(pattern).exists():  # no match: kept only when it names an existing file
            out.append(pattern)
    return out


def cmd_search(args: argparse.Namespace) -> None:
    """Evolve the worst map for one policy and write ``<out-dir>/<victim key>.json``.

    The minimum of many noisy scores is biased low, so the found maps, the worst map of the
    starting bank and the policy's score on held-out maps are all re-scored with fresh games
    before they are compared.
    """
    out = Path(args.out_dir) / f"{victim_key(args.victim)}.json"
    if out.exists() and not args.force:
        logger.info("%s exists; skipping (use --force to redo)", out)
        return
    # 1. the policy, played through the tournament's controller factory
    cfg, device = EnvConfig(), _device(args.device)
    factory = ControllerFactory(cfg, device)
    agent = _agent(args.victim)
    # 2. evolutionary search, starting from maps of --start-split
    search_cfg = SearchConfig(pop=args.pop, elite=args.elite, gens=args.gens, games=args.games,
                              seed=args.seed)
    evolution = search(factory, agent, load_maps(args.start_split).numpy(), cfg, device,
                       search_cfg)
    # 3. re-score the --top most adversarial maps of the final population (lowest score first)
    fresh_seed = 10_000 + args.seed  # new games for every comparison, after the search
    top = evolution["population"][: args.top]
    found = []
    for m in top:
        found.append(fresh_score(factory, agent, m["map"], args.eval_games, cfg, device,
                                 fresh_seed))
    # 4. the baseline (held-out maps) and the bank's worst map, re-scored with the same fresh
    #    seed; then each found map with its search record and its fresh score
    baseline = fresh_score(factory, agent, load_maps(args.baseline_split).numpy(),
                           args.eval_games, cfg, device, fresh_seed)
    worst_bank: dict[str, Any] = {"map": encode_grid(evolution["worst_bank"])}
    worst_bank.update(fresh_score(factory, agent, evolution["worst_bank"], args.eval_games, cfg,
                                  device, fresh_seed))
    found_maps = []
    for m, fresh in zip(top, found):
        found_map: dict[str, Any] = {"map": encode_grid(m["map"]), "search_score": m["score"],
                                     "search_games": m["games"], "born": m["born"],
                                     "wall_fraction": wall_fraction(m["map"])}
        found_map.update(fresh)
        found_maps.append(found_map)
    # 5. write everything
    write_json(out, {
        "victim": agent["id"], "ckpt": args.victim, "bots": list(BOTS),
        "search": {"pop": search_cfg.pop, "elite": search_cfg.elite, "gens": search_cfg.gens,
                   "games": search_cfg.games, "seed": search_cfg.seed,
                   "start_split": args.start_split},
        "curve": evolution["curve"],
        "baseline": baseline,
        "worst_bank": worst_bank,
        "found": found_maps,
    })


def cmd_transfer(args: argparse.Namespace) -> None:
    """Every policy on every policy's best found map: a ``[policy, map]`` score matrix."""
    files = []
    for path in _expand(args.results):
        files.append(json.loads(Path(path).read_text()))
    files.sort(key=_victim)
    cfg, device = EnvConfig(), _device(args.device)
    grids = []  # each policy's best found map
    for f in files:
        grids.append(_decode(f["found"][0]["map"], cfg.grid_size))
    maps = np.stack(grids)
    agents = []
    for f in files:
        agents.append(_agent(f["ckpt"]))
    scores = transfer_matrix(ControllerFactory(cfg, device), agents, maps, args.games, cfg,
                             device, args.seed)
    policies = []
    for a in agents:
        policies.append(a["id"])
    victims = []
    for f in files:
        victims.append(f["victim"])
    write_json(args.out, {"policies": policies, "maps": victims, "score": scores.tolist(),
                          "games_per_bot": args.games})


def _decode(text: str, size: int) -> np.ndarray:
    """Inverse of ``encode_grid``: a string of ``0``/``1`` cells -> a ``[size, size]`` grid."""
    return (np.frombuffer(text.encode(), dtype=np.uint8) - ord("0")).reshape(size, size)


def _attack_scores(path: Path) -> dict[str, dict[str, float]]:
    """Victim -> exploiter variant (``e7``, ``fresh``, ``init``) -> final score, from the stress
    test's attack file (empty when the file does not exist)."""
    attack: dict[str, dict[str, float]] = {}
    if not path.exists():
        return attack
    for row in json.loads(path.read_text()):
        if row.get("final") and row["variant"] in ("e7", "fresh", "init"):
            attack.setdefault(row["victim"], {})[row["variant"]] = row["score"]
    return attack


def cmd_report(args: argparse.Namespace) -> None:
    """Merge the per-policy search files and the transfer matrix into one JSON, and write each
    policy's found map as a map editor file in ``--map-dir``."""
    files = []
    for path in _expand(args.results):
        files.append(json.loads(Path(path).read_text()))
    files.sort(key=_victim)
    # 1. the stress test's exploiter scores per victim, to compare attacks by map and by opponent
    attack = _attack_scores(Path(args.attack))
    # 2. per policy: its best found map as an editor file, and a summary row
    rows = []
    map_dir = Path(args.map_dir)
    map_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        best = f["found"][0]  # the search's best map, re-scored with fresh games
        size = int(round(len(best["map"]) ** 0.5))  # the string holds size x size cells
        (map_dir / f"{f['victim']}.json").write_text(json.dumps(
            {"size": size, "symmetric": True, "map": best["map"],
             "source": f"adversarial map for the self-play policy {f['victim']} (score "
                       f"{best['score']:.3f} against the bots, against "
                       f"{f['baseline']['score']:.3f} on test maps)"},
            indent=1) + "\n")
        top_found = []  # the fresh score of each re-scored map
        for m in f["found"]:
            top_found.append(m["score"])
        rows.append({
            "victim": f["victim"], "scheme": f["victim"].split("_")[0], "ckpt": f["ckpt"],
            "baseline": f["baseline"]["score"], "worst_bank": f["worst_bank"]["score"],
            "found": best["score"], "found_per_bot": best["per_bot"],
            "drop": f["baseline"]["score"] - best["score"],
            "search_score": best["search_score"], "born": best["born"],
            "wall_fraction": best["wall_fraction"],
            "top_found": top_found,
            "exploitability": attack.get(f["victim"], {}),
        })
    # 3. the merged file (the transfer matrix only if that stage ran)
    transfer = (json.loads(Path(args.transfer).read_text()) if Path(args.transfer).exists()
                else None)
    curves = {}
    for f in files:
        curves[f["victim"]] = f["curve"]
    maps = {}
    for f in files:
        maps[f["victim"]] = f["found"][0]["map"]
    worst_bank_maps = {}
    for f in files:
        worst_bank_maps[f["victim"]] = f["worst_bank"]["map"]
    write_json(args.out, {"rows": rows, "transfer": transfer, "curves": curves, "maps": maps,
                          "worst_bank_maps": worst_bank_maps})


def cmd_export_app(args: argparse.Namespace) -> None:
    """Copy the chosen self-play policies and write a registry that adds them.

    The copies go to ``adversarial_maps/`` next to the registry (models/adversarial_maps/).
    """
    registry = json.loads(Path(args.registry).read_text())
    copy_dir = Path(args.registry).parent / "adversarial_maps"
    copy_dir.mkdir(parents=True, exist_ok=True)
    known = set()
    for e in registry:
        known.add(e["id"])
    ckpts = _expand(args.victims or [])
    if args.from_report:  # the policies the found maps hurt most and least
        rows = sorted(json.loads(Path(args.from_report).read_text())["rows"],
                      key=_largest_drop_first)
        if len(rows) > 1:
            ckpts += [rows[0]["ckpt"], rows[-1]["ckpt"]]
        else:
            ckpts += [rows[0]["ckpt"]]
    unique_ckpts = []  # each checkpoint once, in order
    for ckpt in ckpts:
        if ckpt not in unique_ckpts:
            unique_ckpts.append(ckpt)
    for ckpt in unique_ckpts:
        key = victim_key(ckpt)
        shutil.copyfile(ckpt, copy_dir / f"E1_{key}.pt")
        if f"e1_{key}" in known:  # already listed: only the copy is refreshed
            continue
        scheme, seed = key.split("_")
        if scheme == "league":
            scheme_label = "League"
        else:
            scheme_label = scheme.upper()
        registry.append({"id": f"e1_{key}", "kind": "net", "path": f"adversarial_maps/E1_{key}.pt",
                         "label": f"{scheme_label} {seed}", "tier": "RL", "elo": None,
                         "subtitle": "self-play duel policy, classic rules (adversarial maps)",
                         "group": "duel"})
    out = Path(args.out)
    out.write_text(json.dumps(registry, indent=2) + "\n")
    logger.info("wrote %s with %d entries", out, len(registry))


def build_parser() -> argparse.ArgumentParser:
    """One subcommand per stage."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    search_parser = subparsers.add_parser("search")
    search_parser.add_argument("--victim", required=True,
                               help="a policy checkpoint, e.g. runs/E1_*/final.pt")
    search_parser.add_argument("--out-dir", default=f"{R}/adversarial_maps")
    search_parser.add_argument("--pop", type=int, default=64)
    search_parser.add_argument("--elite", type=int, default=16)
    search_parser.add_argument("--gens", type=int, default=25)
    search_parser.add_argument("--games", type=int, default=8,
                               help="games per map per bot per generation")
    search_parser.add_argument("--eval-games", type=int, default=256,
                               help="fresh games per bot at the end")
    search_parser.add_argument("--top", type=int, default=3,
                               help="found maps re-scored at the end")
    search_parser.add_argument("--start-split", default="val")
    search_parser.add_argument("--baseline-split", default="test_id")
    search_parser.add_argument("--seed", type=int, default=0)
    search_parser.add_argument("--device", default=None)
    search_parser.add_argument("--force", action="store_true")
    search_parser.set_defaults(func=cmd_search)

    transfer_parser = subparsers.add_parser("transfer")
    transfer_parser.add_argument("--results", nargs="+",
                                 default=[f"{R}/adversarial_maps/*.json"])
    transfer_parser.add_argument("--games", type=int, default=128)
    transfer_parser.add_argument("--seed", type=int, default=20_000)
    transfer_parser.add_argument("--device", default=None)
    transfer_parser.add_argument("--out", default=f"{R}/adversarial_maps_transfer.json")
    transfer_parser.set_defaults(func=cmd_transfer)

    report_parser = subparsers.add_parser("report")
    report_parser.add_argument("--results", nargs="+",
                               default=[f"{R}/adversarial_maps/*.json"])
    report_parser.add_argument("--transfer", default=f"{R}/adversarial_maps_transfer.json")
    report_parser.add_argument("--attack", default=f"{R}/stress_test_attack.json")
    report_parser.add_argument("--map-dir", default="data/maps/adversarial")
    report_parser.add_argument("--out", default=f"{R}/adversarial_maps.json")
    report_parser.set_defaults(func=cmd_report)

    export_parser = subparsers.add_parser("export-app")
    export_parser.add_argument("--victims", nargs="*", default=[])
    export_parser.add_argument("--from-report", default=None,
                               help="adversarial_maps.json: add the policies its maps hurt most "
                                    "and least")
    export_parser.add_argument("--registry", default="models/registry.json")
    export_parser.add_argument("--out", default="models/registry_adversarial_maps.json")
    export_parser.set_defaults(func=cmd_export_app)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and run the chosen stage."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.func(args)  # the cmd_* function of the chosen stage


if __name__ == "__main__":
    main()
