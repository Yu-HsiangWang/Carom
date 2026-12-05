"""Dodger for Arena v2: imitate an LLM-written program in seven-tank matches (BC + DAgger).

``carom-imitate2 --teacher data/results/codegen_v2/fable/program.py
--warm-start runs/E11_dodger_mse_.../final.pt --opponents runs/E10_*/final.pt
--out runs/E12_dodger``
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

import torch

from carom.env.brawl_maps import BRAWL_MAP_PATH
from carom.env.brawl_obs import brawl_layout
from carom.env.config import arena2_config
from carom.env.maps import load_maps
from carom.eval.brawl_match import v1_policy_as_v2
from carom.models import ModelConfig, PolicyNet, build_model
from carom.rl.checkpoint import load_policy, save_policy
from carom.rl.imitation import ImitationConfig, agreement, train_student
from carom.rl.imitation2 import collect_v2

logger = logging.getLogger(__name__)


def _student(warm: Path | None, hidden: int) -> tuple[PolicyNet, ModelConfig]:
    """The student and its config: a fresh ``entity_gru2`` network, or the ``--warm-start``
    checkpoint (an Arena v1 network is converted to the v2 inputs)."""
    if warm is None:
        model_cfg = ModelConfig(name="entity_gru2", hidden=hidden)
        return build_model(model_cfg, brawl_layout(arena2_config())), model_cfg  # type: ignore[arg-type]
    payload = torch.load(warm, map_location="cpu", weights_only=False)
    model_cfg = replace(ModelConfig(**payload["model_cfg"]), name="entity_gru2")
    if payload["model_cfg"]["name"] == "entity_gru2":
        return load_policy(warm)[0].train(), model_cfg
    return v1_policy_as_v2(warm).train(), model_cfg


def main(argv: list[str] | None = None) -> None:
    """Run the DAgger rounds and save ``final.pt`` plus per-round statistics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--warm-start", type=Path, default=None)
    parser.add_argument("--opponents", nargs="*", default=[])
    parser.add_argument("--loss", choices=["mse", "ce"], default="mse")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    cfg = replace(arena2_config(), dr_enabled=False)
    ic = ImitationConfig(loss=args.loss, rounds=args.rounds, envs=args.envs, steps=args.steps,
                         chunk=args.chunk, epochs=args.epochs)
    model, model_cfg = _student(args.warm_start, args.hidden)
    code, maps = args.teacher.read_text(), load_maps("train", path=BRAWL_MAP_PATH)
    dataset, rounds = None, []
    for r in range(ic.rounds):
        # 1. collect seven-tank matches, recording slot 0: the teacher drives it in a beta share
        #    of the episodes (all of them in round 0), the student in the rest; every step is
        #    labelled with the teacher's action (DAgger)
        beta = ic.beta_decay ** r
        new = collect_v2(code, model if r else None, beta, cfg, maps, ic, args.seed + r,
                         args.opponents)
        # 2. how often the student already picks the teacher's action, before training on it
        on_policy = agreement(model, new, ic.chunk)
        # 3. train on the data of all rounds so far
        dataset = new if dataset is None else dataset + new
        stats = train_student(model, dataset, ic)
        row = {"round": r, "beta": beta, "samples": int(dataset.labels[..., 0].numel()),
               "teacher_share": new.teacher_share, "agreement_before": on_policy,
               "agreement_after": agreement(model, new, ic.chunk)}
        row.update(stats)  # the training statistics of this round
        rounds.append(row)
        logger.info("round %s", rounds[-1])
    # 4. save the student and the per-round statistics
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {"algo": "imitation", "loss": args.loss, "teacher": str(args.teacher),
            "rules": "arena_v2", "rounds": ic.rounds, "tag": args.out.name,
            "warm_start": str(args.warm_start)}
    save_policy(args.out / "final.pt", model.eval(), model_cfg, meta, env_cfg=cfg)
    (args.out / "rounds.json").write_text(json.dumps({"rounds": rounds}, indent=2) + "\n")


if __name__ == "__main__":
    main()
