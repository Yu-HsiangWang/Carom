"""Evaluate trained agents: ``carom-eval <tournament|generalization|perturb|deathmatch|...> ...``.

One subcommand per evaluation. ``tournament`` plays a round robin and fits Bradley-Terry Elo
ratings; ``generalization`` and ``perturb`` play agents against the scripted bots on held-out
maps and under perturbed dynamics; ``make-exploit-jobs`` and ``exploit-final`` set up and score
the exploiter test; ``deathmatch`` plays the showcase lineup in free-for-alls; ``dodge`` fires
standard drills at each agent. Example:
``carom-eval tournament --entries data/results/entries.json --out data/results/tournament.json``.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import torch

from carom.env.config import EnvConfig, arena_config
from carom.env.ffa import DeathmatchConfig
from carom.env.maps import load_maps
from carom.eval.deathmatch import play_deathmatch
from carom.eval.exploit import exploit_job_line, exploitability
from carom.eval.generalization import generalization_table, perturbation_table
from carom.eval.tournament import run_tournament

logger = logging.getLogger(__name__)
REFLEX_HELP = ("shield every agent's drive and turn with the dodge reflex, as the web app does "
               "(off by default: research numbers measure the agents alone)")


def _device(name: str | None) -> str:
    """The requested device, else CUDA when available, else the CPU."""
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _write(path: Path, obj: object) -> None:
    """Write ``obj`` as indented JSON, creating the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")
    logger.info("wrote %s", path)


def _lineup_slot(entry: dict[str, Any]) -> int:
    """Sort key: a registry entry's slot in the default lineup."""
    return entry["lineup"]


def _hit_rate(row: dict[str, Any]) -> float:
    """Sort key: how often the drills hit the agent."""
    return row["hit_rate"]


def cmd_tournament(args: argparse.Namespace) -> None:
    """Round robin between the entries + Bradley-Terry Elo."""
    entries = json.loads(Path(args.entries).read_text())
    cfg = arena_config() if args.rules == "arena" else EnvConfig()
    out = run_tournament(entries, load_maps(args.split), args.games_per_pair, cfg,
                         _device(args.device), seed=args.seed)
    out["split"], out["rules"] = args.split, args.rules
    _write(Path(args.out), out)


def cmd_generalization(args: argparse.Namespace) -> None:
    """Agents vs scripted bots on test_id and held-out maze maps."""
    agents = json.loads(Path(args.agents).read_text())
    rows = generalization_table(agents, args.bots, n_games=args.games, device=_device(args.device))
    _write(Path(args.out), rows)


def cmd_perturb(args: argparse.Namespace) -> None:
    """Agents vs scripted bots under perturbed dynamics."""
    agents = json.loads(Path(args.agents).read_text())
    rows = perturbation_table(agents, args.bots, n_games=args.games, device=_device(args.device))
    _write(Path(args.out), rows)


def cmd_make_exploit_jobs(args: argparse.Namespace) -> None:
    """Write one exploiter-training queue line per target checkpoint."""
    lines = []
    for target in args.targets:
        # runs/E1_pfsp_s0_<timestamp>/final.pt -> tag E7_pfsp_s0; other runs keep their name
        run = Path(target).parent.name
        tag = "E7_" + "_".join(run.split("_")[1:3]) if run.startswith("E1_") else f"E7_{run}"
        lines.append(exploit_job_line(target, args.budget, args.seed, tag))
    header = "# Exploiter test: exploiters vs frozen self-play agents\n"
    Path(args.out).write_text(header + "\n".join(lines) + "\n")
    logger.info("wrote %d jobs to %s", len(lines), args.out)


def cmd_exploit_final(args: argparse.Namespace) -> None:
    """Exploiter-vs-target score for every finished exploiter-test run."""
    from omegaconf import OmegaConf

    rows = []
    maps = load_maps(args.split)
    runs = []
    for path in args.exploiters:
        runs.append(Path(path))
    for run in sorted(runs):
        if not (run / "final.pt").exists():  # still training
            continue
        # the frozen policy this exploiter was trained against
        target = OmegaConf.load(run / "config.yaml").selfplay.target_ckpt
        row = exploitability(run / "final.pt", target, maps, args.games, EnvConfig(),
                             _device(args.device))
        row["run"] = run.name
        rows.append(row)
    _write(Path(args.out), rows)


def _deathmatch_entries(registry: list[dict[str, Any]],
                        ids: list[str] | None) -> list[dict[str, Any]]:
    """The registry entries named by ``ids``, in that order; without ids, the entries with a
    lineup slot, in slot order."""
    entries: list[dict[str, Any]] = []
    if ids:
        by_id = {}
        for e in registry:
            by_id[e["id"]] = e
        for i in ids:
            entries.append(by_id[i])
        return entries
    for e in registry:
        if e.get("lineup"):
            entries.append(e)
    entries.sort(key=_lineup_slot)
    return entries


def cmd_deathmatch(args: argparse.Namespace) -> None:
    """Headless 3-minute deathmatches between the registry's default lineup (or ``--ids``)."""
    from carom.web.model_cache import load_registry

    registry = load_registry(Path(args.registry))
    entries = _deathmatch_entries(registry, args.ids)
    # Arena rules as soon as one tank plays them; a match lasts three games (3 x 60 s).
    arena = False
    for e in entries:
        if e.get("rules") == "arena":
            arena = True
            break
    cfg = arena_config() if arena else EnvConfig()
    dm = DeathmatchConfig(match_steps=3 * cfg.max_steps)
    out = play_deathmatch(entries, load_maps(args.split), cfg, dm, args.matches, args.seed,
                          reflex=args.reflex)
    _write(Path(args.out), out)


def _close_controller(controller: object) -> None:
    """Call the controller's ``close()``, if it has one."""
    close = getattr(controller, "close", None)
    if close is not None:
        close()


def cmd_dodge(args: argparse.Namespace) -> None:
    """Standardized incoming-fire drills: how often each agent gets out of the way."""
    from carom.eval.dodge import IdleController, dodge_rate
    from carom.eval.tournament import ControllerFactory

    cfg = arena_config() if args.rules == "arena" else EnvConfig()
    device = _device(args.device)
    factory = ControllerFactory(cfg, device)
    maps = load_maps(args.split)
    # 1. baseline: a tank that never moves
    idle: dict[str, Any] = {"id": "idle"}
    idle.update(dodge_rate(IdleController(), maps, cfg, args.drills, args.seed, device,
                           args.volley, args.reflex))
    rows: list[dict[str, Any]] = [idle]
    # 2. the same drills (same seed) for every agent
    for entry in json.loads(Path(args.agents).read_text()):
        controller = factory(entry, args.drills)
        try:
            row: dict[str, Any] = {"id": entry["id"]}
            row.update(dodge_rate(controller, maps, cfg, args.drills, args.seed, device,
                                  args.volley, args.reflex))
            rows.append(row)
        finally:  # LLM programs run in a worker process, which must be stopped
            _close_controller(controller)
    # 3. best dodgers (lowest hit rate) first
    rows.sort(key=_hit_rate)
    _write(Path(args.out), {"drills": args.drills, "split": args.split, "rules": args.rules,
                            "volley": args.volley, "reflex": args.reflex, "rows": rows})


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with one subcommand per evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    tournament = subparsers.add_parser("tournament", help="round robin + Bradley-Terry Elo")
    tournament.add_argument("--entries", required=True)
    tournament.add_argument("--split", default="test_id")
    tournament.add_argument("--games-per-pair", type=int, default=512)
    tournament.add_argument("--rules", choices=["classic", "arena"], default="classic")
    tournament.add_argument("--seed", type=int, default=0)
    tournament.add_argument("--device", default=None)
    tournament.add_argument("--out", default="data/results/tournament.json")
    tournament.set_defaults(func=cmd_tournament)

    # generalization and perturb take the same flags
    bots = ["random", "chaser", "sniper", "kiter"]
    for name, func, out in (("generalization", cmd_generalization, "generalization.json"),
                            ("perturb", cmd_perturb, "perturbation.json")):
        vs_bots = subparsers.add_parser(name)
        vs_bots.add_argument("--agents", required=True)
        vs_bots.add_argument("--bots", nargs="+", default=bots)
        vs_bots.add_argument("--games", type=int, default=512)
        vs_bots.add_argument("--device", default=None)
        vs_bots.add_argument("--out", default=f"data/results/{out}")
        vs_bots.set_defaults(func=func)

    jobs = subparsers.add_parser("make-exploit-jobs")
    jobs.add_argument("--targets", nargs="+", required=True)
    jobs.add_argument("--budget", type=int, required=True)
    jobs.add_argument("--seed", type=int, default=0)
    jobs.add_argument("--out", default="scripts/jobs/exploiters.txt")
    jobs.set_defaults(func=cmd_make_exploit_jobs)

    exploit = subparsers.add_parser("exploit-final")
    exploit.add_argument("--exploiters", nargs="+", required=True)
    exploit.add_argument("--split", default="test_id")
    exploit.add_argument("--games", type=int, default=2048)
    exploit.add_argument("--device", default=None)
    exploit.add_argument("--out", default="data/results/exploitability.json")
    exploit.set_defaults(func=cmd_exploit_final)

    deathmatch = subparsers.add_parser("deathmatch",
                                       help="headless showcase deathmatches (K/D table)")
    deathmatch.add_argument("--registry", default="models/registry.json")
    deathmatch.add_argument("--ids", nargs="*", default=None)
    deathmatch.add_argument("--matches", type=int, default=8)
    deathmatch.add_argument("--split", default="test_ood")
    deathmatch.add_argument("--seed", type=int, default=0)
    deathmatch.add_argument("--reflex", action="store_true", help=REFLEX_HELP)
    deathmatch.add_argument("--out", default="data/results/deathmatch.json")
    deathmatch.set_defaults(func=cmd_deathmatch)

    dodge = subparsers.add_parser("dodge",
                                  help="standardized incoming-fire drills (hit/dodge rate)")
    dodge.add_argument("--agents", required=True)
    dodge.add_argument("--drills", type=int, default=512)
    dodge.add_argument("--rules", choices=["classic", "arena"], default="classic")
    dodge.add_argument("--volley", type=int, default=1,
                       help="fire each drill as a fan of this many shells (Arena rules: 1-5)")
    dodge.add_argument("--split", default="test_id")
    dodge.add_argument("--seed", type=int, default=0)
    dodge.add_argument("--device", default=None)
    dodge.add_argument("--reflex", action="store_true", help=REFLEX_HELP)
    dodge.add_argument("--out", default="data/results/dodge.json")
    dodge.set_defaults(func=cmd_dodge)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and run the chosen evaluation."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.func(args)  # the cmd_* function of the chosen subcommand


if __name__ == "__main__":
    main()
