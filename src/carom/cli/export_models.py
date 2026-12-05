"""Turn finished runs and LLM-written programs into tournament entries and a web registry.

``carom-export-models --list-entries data/results/entries.json`` (before the tournament)
lists every finished run, every LLM program and the scripted bots as tournament entries.
``carom-export-models --tournament data/results/tournament.json --out models`` (after) copies
the agents the web app offers into ``models/`` and writes ``models/registry.json`` with their
labels, colors, tiers and Elo; ``--arena-tournament`` merges in the Arena showcase agents and
``--generations`` adds one run's training snapshots.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import json
import logging
import pickle
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)
_RUN = re.compile(r"^(E\d+_[A-Za-z0-9_-]+?)_\d{8}_\d{6}$")  # <tag>_<date>_<time>; group 1: tag
BOTS = ("random", "chaser", "sniper", "kiter")
SHOWCASE = {  # id -> (label, color, subtitle)
    "E8_binary": ("RL·Binary", "#2b6cb0", "self-play RL · win/loss reward"),
    "E8_sparse": ("RL·Sparse", "#0f766e", "self-play RL · hit-event reward"),
    "E8_dense": ("RL·Dense", "#6b46c1", "self-play RL · dense shaped reward"),
    # The six showcase tanks (Arena rules, design doc section 18).
    "E10_sparse": ("RL·Sparse", "#0f766e", "self-play PPO · hit-event reward"),
    "E10_dense": ("RL·Dense", "#6b46c1", "self-play PPO · dense shaped reward"),
    "E10_binary": ("RL·Binary", "#2b6cb0", "self-play PPO · win/loss reward"),
    "E10_omni": ("RL·Omni", "#be185d", "dense reward + OmniReset/CSRL start states"),
    "E10_omni_fan": ("RL·Omni", "#be185d", "RL·Omni + 200M steps of fan-dodge drills"),
    "E10_omni_more": ("RL·Omni+", "#9d174d", "control: RL·Omni + 200M steps, no fan drills"),
    "E11_dodger_mse": ("Dodger", "#b7791f", "imitates Claude's program (MSE loss)"),
    "E11_dodger_ce": ("Dodger·CE", "#a16207", "imitates Claude's program (cross-entropy)"),
}
# Arm of the learner and start-state study (tag without seed) -> (label, color, subtitle); the
# best seed of each arm is exported.
LEARNER_ARMS = {
    "E9_ppo_std": ("PPO", "#1d4ed8", "on-policy RL · win/loss reward"),
    "E9_ppo_csrl": ("PPO+CSRL", "#0891b2", "on-policy RL · CSRL reset curriculum"),
    "E9_dqn_std": ("DQN", "#be185d", "off-policy RL · replay + target network"),
    "E9_dqn_csrl": ("DQN+CSRL", "#4d7c0f", "off-policy RL · CSRL reset curriculum"),
    "E9_ppo_drill": ("PPO+CSRL+dodge", "#7c3aed", "on-policy RL · CSRL with dodge drills"),
}
APP_BOTS = ("chaser", "kiter", "sniper")  # the scripted opponents the app offers
SELFPLAY_SCHEMES = {  # self-play scheme -> (label, subtitle); the app offers its best seed
    "E1_pfsp": ("PFSP", "self-play PPO · prioritized fictitious self-play"),
    "E1_fsp": ("FSP", "self-play PPO · fictitious self-play"),
    "E1_naive": ("Naive", "self-play PPO · always against its latest self"),
    "E1_league": ("League", "self-play PPO · league with exploiters"),
}
LLM_COLORS = {"claude": "#c05621", "qwen": "#c53030"}
LLM_NAMES = {"claude": "Claude", "qwen": "Qwen"}
BOT_LABELS = {"chaser": ("Planner", "BFS path-planning bot")}
_SEED = re.compile(r"_s\d+$")  # the seed suffix of a tag: E1_pfsp_s3 -> E1_pfsp


def best_arm_seeds(elos: dict[str, float]) -> dict[str, str]:
    """Arm of the learner and start-state study -> id of its best seed by Elo."""
    best: dict[str, str] = {}
    for eid, elo in elos.items():
        arm = _SEED.sub("", eid)
        if arm in LEARNER_ARMS and (arm not in best or elo > elos[best[arm]]):
            best[arm] = eid
    return best


def _best(elos: dict[str, float], key: Callable[[str], str | None]) -> list[str]:
    """For each key, the id with the highest Elo among the ids mapped to it (None: skip)."""
    best: dict[str, str] = {}
    for eid, elo in elos.items():
        k = key(eid)
        if k is not None and (k not in best or elo > elos[best[k]]):
            best[k] = eid
    return list(best.values())


def app_groups(elos: dict[str, float], kinds: dict[str, str]) -> dict[str, str]:
    """The agents the web app offers -> their picker group (the user's list, 2026-11-29).

    The showcase lineup and the three named bots; under the classic rules one research agent
    per training scheme (the best seed of each self-play scheme, the best champion run, the
    best seed of each learner-study arm, the best program per LLM). Extra seeds, ablations and
    controls stay out of the app.

    Args:
        elos: Tournament Elo per entry id.
        kinds: Entry id -> ``net``, ``code`` or ``scripted``.

    Returns:
        Entry id -> ``bot``, ``showcase`` or ``research``.
    """
    ids = set(elos)
    groups: dict[str, str] = {}
    for bot in APP_BOTS:
        if bot in ids:
            groups[bot] = "bot"
    if _is_arena_tournament(ids):
        for i in arena_lineup(elos, ids):
            groups[i] = "showcase"
        return groups

    def selfplay_scheme(eid: str) -> str | None:
        """``E1_pfsp_s3`` -> ``E1_pfsp``; None outside the self-play scheme comparison."""
        scheme = _SEED.sub("", eid)
        return scheme if scheme in SELFPLAY_SCHEMES else None

    def champion_run(eid: str) -> str | None:
        """``champion`` for every champion run (``E8_*``); None otherwise."""
        return "champion" if eid.startswith("E8_") else None

    def program_llm(eid: str) -> str | None:
        """``claude_p1_minimal`` -> ``claude`` for an LLM program; None for other kinds."""
        return eid.split("_")[0] if kinds.get(eid) == "code" else None

    research = (_best(elos, selfplay_scheme)
                + _best(elos, champion_run)
                + list(best_arm_seeds(elos).values())
                + _best(elos, program_llm))
    for i in research:
        groups[i] = "research"
    return groups


def _is_arena_tournament(ids: set[str]) -> bool:
    """True if some id is an Arena-rules entry: an Arena v1 run (``E10_*``) or an Arena Claude
    program."""
    for i in ids:
        if i.startswith(("E10_", "claude_arena_")):
            return True
    return False


def _with_prefix(ids: set[str], prefix: str) -> list[str]:
    """The ids that start with ``prefix``."""
    found = []
    for i in ids:
        if i.startswith(prefix):
            found.append(i)
    return found


def arena_lineup(elos: dict[str, float], ids: set[str]) -> list[str]:
    """The six showcase tanks (the user's lineup): the best Arena-rules Claude program, RL
    with sparse, dense and binary rewards, RL-Omni (or its fan-drill fine-tune, whichever has
    the higher Arena Elo), and Dodger (the MSE-trained one)."""
    def elo_of(eid: str) -> float:
        """Sort key: the entry's Elo."""
        return elos[eid]

    def top(cands: list[str]) -> list[str]:
        """The candidate with the highest Elo, as a list (empty if there is none)."""
        if not cands:
            return []
        return [max(cands, key=elo_of)]

    # Dodger: the MSE-trained one, else any Dodger
    dodger = _with_prefix(ids, "E11_dodger_mse")
    if not dodger:
        dodger = _with_prefix(ids, "E11_dodger")
    rewards = []  # RL with sparse, dense and binary rewards
    for i in ("E10_sparse", "E10_dense", "E10_binary"):
        if i in ids:
            rewards.append(i)
    omni = []  # RL-Omni and its fan-drill fine-tune
    for i in ("E10_omni", "E10_omni_fan"):
        if i in ids:
            omni.append(i)
    return top(_with_prefix(ids, "claude_arena_")) + rewards + top(omni) + top(dodger)


def lineup(elos: dict[str, float], ids: set[str]) -> list[str]:
    """Default deathmatch lineup, one idea per tank: the best champion run, the PPO+CSRL arm,
    the better DQN arm, the best Claude and Qwen programs, and the planner bot."""
    if _is_arena_tournament(ids):
        return arena_lineup(elos, ids)

    def elo_of(eid: str) -> float:
        """Sort key: the entry's Elo."""
        return elos[eid]

    def top(cands: list[str]) -> list[str]:
        """The candidate in ``ids`` with the highest Elo, as a list (empty if there is none)."""
        playing = []
        for c in cands:
            if c in ids:
                playing.append(c)
        if not playing:
            return []
        return [max(playing, key=elo_of)]

    # the best seed of each learner-study arm, among the ids
    elos_in_ids = {}
    for k, v in elos.items():
        if k in ids:
            elos_in_ids[k] = v
    arm_seeds = best_arm_seeds(elos_in_ids)
    ppo_arms = []
    for arm in ("E9_ppo_csrl", "E9_ppo_drill"):
        if arm in arm_seeds:
            ppo_arms.append(arm_seeds[arm])
    dqn_arms = []
    for arm in ("E9_dqn_std", "E9_dqn_csrl"):
        if arm in arm_seeds:
            dqn_arms.append(arm_seeds[arm])
    return (top(_with_prefix(ids, "E8_"))
            + top(ppo_arms)
            + top(dqn_arms)
            + top(_with_prefix(ids, "claude_"))
            + top(_with_prefix(ids, "qwen_"))
            + top(["chaser"]))


def _net_rules(run: Path) -> str:
    """``arena`` if the run trained under Arena rules (volleys), else ``classic``: read from
    the run's ``config.yaml``, or from the checkpoint for runs without one (imitation)."""
    from omegaconf import DictConfig, OmegaConf

    from carom.rl.checkpoint import load_policy

    if (run / "config.yaml").exists():
        cfg = OmegaConf.load(run / "config.yaml")
        env = cfg.get("env") if isinstance(cfg, DictConfig) else None
        volley = int(env.get("volley_max", 1)) if env else 1
    else:
        try:
            volley = int(load_policy(run / "final.pt")[1]["env_cfg"].get("volley_max", 1))
        except (pickle.UnpicklingError, RuntimeError, OSError, KeyError):
            logger.warning("cannot read %s; assuming classic rules", run / "final.pt")
            volley = 1
    return "arena" if volley > 1 else "classic"  # volleys of several shells: Arena rules


def discover_entries(runs: Path, codegen: Path,
                     codegen_arena: Path | None = None) -> list[dict[str, Any]]:
    """Every finished experiment run (E-prefixed tag), every LLM best program, the bots,
    each tagged with the rules it plays under (``classic``, ``arena`` or ``any``).

    Args:
        runs: Folder of the run directories (``<tag>_<date>_<time>``).
        codegen: Folder of the classic-rules LLM programs (``<llm>/<prompt>/best.py``).
        codegen_arena: The same for the Arena-rules programs, if any.

    Returns:
        Tournament entries: dicts with ``id``, ``kind``, ``path`` or ``bot``, ``group``, ``rules``.
    """
    entries: list[dict[str, Any]] = []
    # 1. trained networks: the latest finished run of every tag
    latest: dict[str, Path] = {}
    for run_dir in sorted(Path(runs).glob("E*_*")):
        match = _RUN.match(run_dir.name)
        if match and (run_dir / "final.pt").exists():
            latest[match.group(1)] = run_dir  # sorted by timestamp: last one wins
    for tag, run_dir in sorted(latest.items()):
        entries.append({"id": tag, "kind": "net", "path": str(run_dir / "final.pt"),
                        "group": tag.split("_")[0], "rules": _net_rules(run_dir)})
    # 2. LLM programs: the best round of every <llm>/<prompt> folder
    for root, rules in ((codegen, "classic"), (codegen_arena, "arena")):
        if root is None:
            continue
        for best in sorted(Path(root).glob("*/*/best.py")):
            llm, prompt = best.parent.parent.name, best.parent.name
            eid = f"{llm}_{prompt}" if rules == "classic" else f"{llm}_arena_{prompt}"
            entries.append({"id": eid, "kind": "code", "path": str(best), "group": "LLM",
                            "llm": llm, "prompt": prompt, "rules": rules})
    # 3. the scripted bots, which play under any rules
    for bot in BOTS:
        entries.append({"id": bot, "kind": "scripted", "bot": bot, "group": "Bot",
                        "rules": "any"})
    return entries


def assign_tiers(elos: dict[str, float]) -> dict[str, str]:
    """Easy / Medium / Hard by Elo tercile; the single best becomes Champion."""

    def elo_of(name: str) -> float:
        """Sort key: the entry's Elo."""
        return elos[name]

    names = sorted(elos, key=elo_of)
    terciles = np.array_split(np.array(names), 3)  # lowest Elo first
    tiers: dict[str, str] = {}
    for tier, group in zip(("Easy", "Medium", "Hard"), terciles):
        for name in group:
            tiers[name] = tier
    tiers[names[-1]] = "Champion"
    return tiers


GEN_COLORS = ("#cbd5e1", "#93c5fd", "#60a5fa", "#3b82f6", "#1d4ed8", "#1e3a8a")


def generation_entries(run: Path, out: Path) -> list[dict[str, Any]]:
    """One run at increasing training progress, for the "Generations" match that shows
    self-play learning: an untrained copy, the 20/40/60/80% checkpoints, and the final one.

    Args:
        run: The run directory (``ckpt/iter_*.pt`` and ``final.pt``).
        out: The models folder; the snapshots are copied to ``out/generations/``.

    Returns:
        Registry entries ``gen_0`` (untrained) to ``gen_<N>`` (the final policy).
    """
    from carom.env.obs import obs_layout
    from carom.models import ModelConfig, build_model
    from carom.rl.checkpoint import _env_cfg_from, load_policy, save_policy

    run, out = Path(run), Path(out)
    (out / "generations").mkdir(parents=True, exist_ok=True)
    sources = sorted((run / "ckpt").glob("iter_*.pt")) + [run / "final.pt"]
    # 1. an untrained network with the run's architecture and rules
    _, meta = load_policy(sources[-1])
    model_cfg = ModelConfig(**meta["model_cfg"])
    env_cfg = _env_cfg_from(meta["env_cfg"])
    total = float(meta.get("env_steps") or 1)  # the final policy's steps: 100%
    tag = _RUN.sub(r"\1", run.name)
    untrained = out / "generations" / "gen_0.pt"
    save_policy(untrained, build_model(model_cfg, obs_layout(env_cfg)), model_cfg,
                {"env_steps": 0}, env_cfg=env_cfg)
    # 2. copies of the checkpoints, with the training steps each one had seen
    snapshots: list[tuple[Path, float]] = [(untrained, 0.0)]
    for i, src in enumerate(sources, start=1):
        dst = out / "generations" / f"gen_{i}.pt"
        shutil.copy(src, dst)
        snapshots.append((dst, float(load_policy(src)[1].get("env_steps") or 0)))
    # 3. one entry per snapshot; rank 1 is the untrained copy
    entries = []
    for rank, snapshot in enumerate(snapshots, start=1):
        path, steps = snapshot
        entries.append({"id": f"gen_{rank - 1}", "kind": "net",
                        "path": f"generations/{path.name}",
                        "label": "Untrained" if rank == 1 else f"Gen {round(100 * steps / total)}%",
                        "tier": "Generations", "elo": None,
                        "color": GEN_COLORS[(rank - 1) % len(GEN_COLORS)],
                        "subtitle": (f"{tag} untrained" if rank == 1 else
                                     f"{tag} after {steps / 1e6:.0f}M steps"),
                        "generation": rank, "group": "generation",
                        "rules": "arena" if env_cfg.volley_max > 1 else "classic"})
    return entries


def _research_tiers(groups: dict[str, str], kinds: dict[str, str],
                    elos: dict[str, float]) -> dict[str, str]:
    """Tier by entry id of the research networks, from their Elo (see ``assign_tiers``)."""
    research_elos: dict[str, float] = {}
    for k, g in groups.items():
        if g == "research" and kinds[k] == "net":
            research_elos[k] = elos[k]
    if not research_elos:
        research_elos = {"": 0.0}
    return assign_tiers(research_elos)


def _net_entry(e: dict[str, Any], out: Path, group: str, tiers: dict[str, str], elo: float,
               showcase: dict[str, tuple[str, str, str]]) -> dict[str, Any]:
    """Copy a network into ``out`` and describe it for the web app.

    Args:
        e: The network's tournament entry.
        out: The models folder.
        group: Its picker group (a ``showcase`` network gets the tier ``RL``).
        tiers: Tier by entry id of the research networks.
        elo: Its tournament Elo.
        showcase: Label, color and subtitle by entry id of the named networks.

    Returns:
        Its registry entry.
    """
    eid = e["id"]
    dst = out / f"{eid}.pt"
    shutil.copy(e["path"], dst)
    # label, color, subtitle: the showcase tables, else the self-play scheme, else the tag
    scheme = SELFPLAY_SCHEMES.get(_SEED.sub("", eid))
    if showcase.get(eid):
        label, color, subtitle = showcase[eid]
    elif scheme:
        label, color, subtitle = scheme[0], "#475569", scheme[1]
    else:
        label = eid.replace("_", " ")
        color = "#475569"
        subtitle = f"{e.get('group')} research run"
    return {"id": eid, "kind": "net", "path": dst.name, "label": label,
            "rules": e.get("rules", "classic"), "group": group,
            "tier": "RL" if group == "showcase" else tiers[eid],
            "elo": round(elo, 1), "color": color, "subtitle": subtitle}


def _code_entry(e: dict[str, Any], out: Path, group: str, elo: float) -> dict[str, Any]:
    """Copy an LLM program into ``out/llm`` and describe it for the web app."""
    eid = e["id"]
    dst = out / "llm" / f"{eid}.py"
    shutil.copy(e["path"], dst)
    llm = e.get("llm", eid.split("_")[0])
    arena_code = "_arena_" in eid or e.get("rules") == "arena"
    name = LLM_NAMES.get(llm, llm)
    return {"id": eid, "kind": "code", "path": f"llm/{dst.name}",
            "rules": "arena" if arena_code else "classic",
            "group": group,
            "label": name if arena_code else f"{name} · classic",
            "tier": "LLM", "elo": round(elo, 1),
            "color": LLM_COLORS.get(llm, "#9c4221"),
            "subtitle": (f"code written by {name}" if arena_code else
                         f"code by {name} ({e.get('prompt', '')})")}


def _bot_entry(e: dict[str, Any], group: str, elo: float) -> dict[str, Any]:
    """Describe a scripted bot for the web app."""
    eid = e["id"]
    label, subtitle = BOT_LABELS.get(eid, (eid.capitalize(), "scripted baseline"))
    bot_entry = dict(e)  # the tournament entry plus the app's fields
    bot_entry.update({"label": label, "tier": "Bot", "group": group,
                      "elo": round(elo, 1), "color": "#64748b",
                      "subtitle": subtitle})
    return bot_entry


def build_registry(tournament: dict[str, Any], out: Path) -> list[dict[str, Any]]:
    """Copy playable agents into ``out`` and describe them for the web app.

    Args:
        tournament: The tournament results (``entries`` and their ``elo``).
        out: The models folder; the registry is written to ``out/registry.json``.

    Returns:
        The registry entries, in the app's picker order.
    """
    out.mkdir(parents=True, exist_ok=True)
    (out / "llm").mkdir(exist_ok=True)
    # 1. which agents the app offers, in which group, tier and colors
    entry_ids = []
    for e in tournament["entries"]:
        entry_ids.append(e["id"])
    ratings = tournament["elo"]  # one Elo per entry, in the same order
    if len(entry_ids) != len(ratings):
        raise ValueError(f"the tournament has {len(entry_ids)} entries but {len(ratings)} "
                         "Elo ratings")
    elos: dict[str, float] = {}
    for eid, elo in zip(entry_ids, ratings):
        elos[eid] = elo
    kinds: dict[str, str] = {}
    for e in tournament["entries"]:
        kinds[e["id"]] = e["kind"]
    groups = app_groups(elos, kinds)
    # research networks get a tier by Elo ({"": 0.0} stands in when there are none)
    tiers = _research_tiers(groups, kinds, elos)
    # labels and colors: the showcase table, plus the best seed of each learner-study arm
    showcase = dict(SHOWCASE)
    for arm, eid in best_arm_seeds(elos).items():
        showcase[eid] = LEARNER_ARMS[arm]
    # 2. copy each offered agent next to the registry and describe it
    registry: list[dict[str, Any]] = []
    for e in tournament["entries"]:
        eid, kind = e["id"], e["kind"]
        if eid not in groups:  # not on the app's tank list
            continue
        if kind == "net":
            registry.append(_net_entry(e, out, groups[eid], tiers, elos[eid], showcase))
        elif kind == "code":
            registry.append(_code_entry(e, out, groups[eid], elos[eid]))
        elif kind == "scripted":
            registry.append(_bot_entry(e, groups[eid], elos[eid]))
    # 3. picker order: by tier, then highest Elo first
    order = {"RL": 0, "LLM": 1, "Champion": 2, "Hard": 3, "Medium": 4, "Easy": 5, "Bot": 6}

    def picker_key(r: dict[str, Any]) -> tuple[int, float]:
        """Sort key: the tier's place in ``order``, then minus the Elo (no Elo counts as 0)."""
        return (order.get(r["tier"], 9), -(r["elo"] or 0))

    registry.sort(key=picker_key)
    # 4. number the default deathmatch lineup's slots
    registry_ids: set[str] = set()
    for r in registry:
        registry_ids.add(r["id"])
    for rank, eid in enumerate(lineup(elos, registry_ids), start=1):
        for r in registry:  # the registry entry of this slot
            if r["id"] == eid:
                r["lineup"] = rank
                break
    (out / "registry.json").write_text(json.dumps(registry, indent=2) + "\n")
    return registry


def merge_registries(classic: list[dict[str, Any]],
                     arena: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One registry for the app: classic research agents plus the Arena showcase agents.
    Shared bots appear once; the default lineup is the Arena one when it exists."""
    has_arena_lineup = False
    for r in arena:
        if r.get("lineup"):
            has_arena_lineup = True
            break
    seen: set[str] = set()
    for r in arena:
        seen.add(r["id"])
    # the classic entries not already in the Arena registry, minus their lineup slots
    kept: list[dict[str, Any]] = []
    for r in classic:
        if r["id"] in seen:
            continue
        entry = dict(r)
        if has_arena_lineup:
            entry.pop("lineup", None)
        kept.append(entry)
    return arena + kept


def main(argv: list[str] | None = None) -> None:
    """Write the tournament entries (``--list-entries``) and/or the web registry
    (``--tournament``)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--codegen", type=Path, default=Path("data/results/codegen"))
    parser.add_argument("--codegen-arena", type=Path, default=Path("data/results/codegen_arena"))
    parser.add_argument("--list-entries", type=Path, default=None)
    parser.add_argument("--tournament", type=Path, default=None)
    parser.add_argument("--arena-tournament", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("models"))
    parser.add_argument("--generations", type=Path, default=None,
                        help="run directory to export at 0/20/40/60/80/100%% training progress")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    # 1. before the tournament: every playable agent as a tournament entry
    if args.list_entries:
        entries = discover_entries(args.runs, args.codegen, args.codegen_arena)
        args.list_entries.parent.mkdir(parents=True, exist_ok=True)
        args.list_entries.write_text(json.dumps(entries, indent=2) + "\n")
        logger.info("wrote %d entries to %s", len(entries), args.list_entries)
    # 2. after it: the registry of the agents the app offers
    if args.tournament:
        registry = build_registry(json.loads(args.tournament.read_text()), args.out)
        # 3. plus the Arena showcase agents, when their tournament ran
        if args.arena_tournament is not None and args.arena_tournament.exists():
            arena = build_registry(json.loads(args.arena_tournament.read_text()), args.out)
            registry = merge_registries(registry, arena)
            (args.out / "registry.json").write_text(json.dumps(registry, indent=2) + "\n")
        # 4. plus one run's training snapshots for the "Generations" match
        if args.generations is not None:
            registry += generation_entries(args.generations, args.out)
            (args.out / "registry.json").write_text(json.dumps(registry, indent=2) + "\n")
        logger.info("registry with %d agents in %s", len(registry), args.out)


if __name__ == "__main__":
    main()
