"""Stress test and hardening of the self-play policies: ``carom-stress-test <stage> ...``.

Stages (``scripts/stress_test.sh`` runs them in order; docs/stress_test.md explains them):

- ``attack-jobs``   queue lines for the stronger exploiters against the self-play policies;
- ``score``         exploiter-vs-target score of finished exploiter runs (+ checkpoints);
- ``harden-jobs``   adversarial fine-tune + matched control for the most exploited victims;
- ``reattack-jobs`` a fresh exploiter against every hardened and control policy;
- ``report``        known-exploit, fresh-exploit and strength comparison for each victim;
- ``followup-jobs`` the follow-up: same-architecture exploiters from random weights and more
                    victim-initialised seeds (``scripts/stress_test.sh followup``).

The ``*-jobs`` stages only write job files for ``carom-queue``; ``score`` and ``report`` play
games and write JSON. Example:
``carom-stress-test attack-jobs --out scripts/jobs/stress_test_attack.txt``.
"""
# AI-generated with Claude (Claude Opus 5.5, Claude app) for Yu-Hsiang (Vito) Wang;
# later edits with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import glob
import json
import logging
from pathlib import Path

import torch

from carom.env.maps import load_maps
from carom.eval.hardening import (
    Budgets,
    attack_lines,
    followup_lines,
    harden_lines,
    hardening_report,
    plan_hardening,
    reattack_lines,
    score_exploiters,
    victim_key,
    write_json,
)

logger = logging.getLogger(__name__)


def _device(name: str | None) -> str:
    """The requested device, else CUDA when available, else the CPU."""
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _expand(patterns: list[str]) -> list[str]:
    """Shell-style globs (also when the shell passed them through unexpanded)."""
    out: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if matches:
            out += matches
        elif Path(pattern).exists():
            # A pattern that matches nothing is kept only when it names an existing file.
            out.append(pattern)
    return out


def _write_jobs(path: str, header: str, lines: list[str]) -> None:
    """Write a ``carom-queue`` job file: a ``# header`` line, then one command per line."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(f"# {header}\n" + "\n".join(lines) + "\n")
    logger.info("wrote %d jobs to %s", len(lines), path)


def _victims(patterns: list[str]) -> dict[str, str]:
    """Victim key -> checkpoint for every finished self-play run (``runs/E1_*/final.pt``)."""
    victims = {}
    for ckpt in _expand(patterns):
        victims[victim_key(ckpt)] = ckpt
    return victims


def cmd_attack_jobs(args: argparse.Namespace) -> None:
    """Stage 1: a fresh and a victim-initialised exploiter job for every self-play victim."""
    victims = _victims(args.victims)
    if not victims:
        raise SystemExit(f"no victim checkpoints match {args.victims}; copy Henry's runs/E1_* "
                         "into runs/ first (docs/stress_test.md, 'Before you start')")
    # Queue order: the schemes of --order first (in that order), then by victim key.
    order: dict[str, int] = {}
    for i, scheme in enumerate(args.order):
        order[scheme] = i

    def queue_position(key: str) -> tuple[int, str]:
        """Sort key: the scheme's place in --order (unlisted schemes last), then the key."""
        return (order.get(key.split("_")[0], len(order)), key)

    ckpts = []
    for key in sorted(victims, key=queue_position):
        ckpts.append(victims[key])
    header = "Stress test stage 1: stronger exploiters against the self-play policies"
    _write_jobs(args.out, header,
                attack_lines(ckpts, Budgets(), args.seed, args.runs_root, args.extra))


def cmd_followup_jobs(args: argparse.Namespace) -> None:
    """The follow-up: exploiters with the victim's architecture but random weights
    (``--arch-seeds``) and more victim-initialised seeds (``--init-seeds``), all at the
    exploiter test's 75M-step budget."""
    victims = _victims(args.victims)
    if not victims:
        raise SystemExit(f"no victim checkpoints match {args.victims}")
    ckpts = []
    for key in sorted(victims):
        ckpts.append(victims[key])
    header = "Stress-test follow-up: architecture vs initialisation, and attacker seeds"
    _write_jobs(args.out, header,
                followup_lines(ckpts, Budgets().init, args.arch_seeds, args.init_seeds,
                               args.runs_root, args.extra))


def cmd_score(args: argparse.Namespace) -> None:
    """Exploiter-vs-target score of finished exploiter runs (and of their fraction
    checkpoints, unless ``--final-only``)."""
    rows = score_exploiters(_expand(args.runs), load_maps(args.split), args.games,
                            _device(args.device), all_ckpts=not args.final_only)
    write_json(args.out, rows)


def cmd_harden_jobs(args: argparse.Namespace) -> None:
    """Stage 2: choose the most exploited victims, save the plan, and write an adversarial
    fine-tune (adv) and a matched control (ctl) job for each."""
    # 1. the plan: victim key -> the exploiters that attacked it
    rows = json.loads(Path(args.attack).read_text())
    plan = plan_hardening(rows, args.top, args.victims or None)
    # 2. save it with each victim's checkpoint; the report stage reads it back
    victims = _victims(args.victim_ckpts)
    plan_ckpts = {}  # victim key -> checkpoint, for the victims in the plan
    for key in plan:
        plan_ckpts[key] = victims[key]
    write_json(args.plan_out, {"plan": plan, "victims": plan_ckpts})
    # 3. the job lines
    header = "Stress test stage 2: adversarial fine-tune (adv) and matched control (ctl)"
    _write_jobs(args.out, header,
                harden_lines(plan, victims, Budgets(), args.adv_frac, args.seed,
                             args.runs_root, args.extra))


def _hardened(runs_root: str) -> dict[str, str]:
    """``adv_<key>`` / ``ctl_<key>`` -> final policy of the latest finished hardening run
    (``E13H_*``)."""
    found: dict[str, str] = {}
    for ckpt in sorted(glob.glob(f"{runs_root}/E13H_*/final.pt")):
        found[victim_key(ckpt)] = ckpt  # sorted by timestamp, so the latest wins
    return found


def cmd_reattack_jobs(args: argparse.Namespace) -> None:
    """Stage 3: a fresh exploiter (the stage-1 recipe) against every hardened and control
    policy."""
    hardened = _hardened(args.runs_root)
    if not hardened:
        raise SystemExit(f"no finished hardening runs (E13H_*) under {args.runs_root}/")
    header = "Stress test stage 3: fresh exploiters against hardened and control policies"
    _write_jobs(args.out, header,
                reattack_lines(sorted(hardened.values()), Budgets(), args.seed,
                               args.runs_root, args.extra))


def cmd_report(args: argparse.Namespace) -> None:
    """One row per hardened victim: the known exploits replayed against the original, adv
    and ctl policies, the fresh attackers' scores (stages 1 and 3), and the score against the
    bots and the original, to catch a patch that costs strength."""
    plan_file = json.loads(Path(args.plan).read_text())
    rows = hardening_report(plan_file["plan"], plan_file["victims"], _hardened(args.runs_root),
                            json.loads(Path(args.attack).read_text()),
                            json.loads(Path(args.reattack).read_text()),
                            load_maps(args.split), args.games, args.bot_games,
                            _device(args.device))
    write_json(args.out, rows)


def build_parser() -> argparse.ArgumentParser:
    """One subcommand per stage."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    results_dir = "data/results"

    def common(stage: argparse.ArgumentParser, out: str) -> None:
        """Flags of the stages that write job files."""
        stage.add_argument("--out", default=out)
        stage.add_argument("--runs-root", default="runs")
        stage.add_argument("--extra", nargs="*", default=[],
                           help="Hydra overrides appended to every job (e.g. num_envs=4096)")

    attack = subparsers.add_parser("attack-jobs")
    common(attack, "scripts/jobs/stress_test_attack.txt")
    attack.add_argument("--victims", nargs="+", default=["runs/E1_*/final.pt"])
    attack.add_argument("--order", nargs="+", default=["league", "pfsp", "fsp", "naive"],
                        help="schemes first in the queue (the headline contrast: league vs pfsp)")
    attack.add_argument("--seed", type=int, default=1)
    attack.set_defaults(func=cmd_attack_jobs)

    followup = subparsers.add_parser("followup-jobs")
    common(followup, "scripts/jobs/stress_test_followup.txt")
    followup.add_argument("--victims", nargs="+", default=["runs/E1_*/final.pt"])
    followup.add_argument("--arch-seeds", type=int, nargs="+", default=[1, 2, 3])
    followup.add_argument("--init-seeds", type=int, nargs="+", default=[2, 3])
    followup.set_defaults(func=cmd_followup_jobs)

    score = subparsers.add_parser("score")
    score.add_argument("--runs", nargs="+", required=True)
    score.add_argument("--games", type=int, default=1024)
    score.add_argument("--split", default="test_id")
    score.add_argument("--final-only", action="store_true")
    score.add_argument("--device", default=None)
    score.add_argument("--out", default=f"{results_dir}/stress_test_attack.json")
    score.set_defaults(func=cmd_score)

    harden = subparsers.add_parser("harden-jobs")
    common(harden, "scripts/jobs/stress_test_harden.txt")
    harden.add_argument("--attack", default=f"{results_dir}/stress_test_attack.json")
    harden.add_argument("--top", type=int, default=3)
    harden.add_argument("--victims", nargs="*", default=None, help="victim keys, e.g. league_s2")
    harden.add_argument("--victim-ckpts", nargs="+", default=["runs/E1_*/final.pt"])
    harden.add_argument("--adv-frac", type=float, default=0.5)
    harden.add_argument("--seed", type=int, default=0)
    harden.add_argument("--plan-out", default=f"{results_dir}/stress_test_plan.json")
    harden.set_defaults(func=cmd_harden_jobs)

    reattack = subparsers.add_parser("reattack-jobs")
    common(reattack, "scripts/jobs/stress_test_reattack.txt")
    reattack.add_argument("--seed", type=int, default=1)
    reattack.set_defaults(func=cmd_reattack_jobs)

    report = subparsers.add_parser("report")
    report.add_argument("--plan", default=f"{results_dir}/stress_test_plan.json")
    report.add_argument("--attack", default=f"{results_dir}/stress_test_attack.json")
    report.add_argument("--reattack", default=f"{results_dir}/stress_test_reattack.json")
    report.add_argument("--runs-root", default="runs")
    report.add_argument("--games", type=int, default=1024)
    report.add_argument("--bot-games", type=int, default=256)
    report.add_argument("--split", default="test_id")
    report.add_argument("--device", default=None)
    report.add_argument("--out", default=f"{results_dir}/stress_test_hardening.json")
    report.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and run the chosen stage."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.func(args)  # the cmd_* function of the chosen stage


if __name__ == "__main__":
    main()
