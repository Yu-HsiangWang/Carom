"""Train "Dodger": a policy network that imitates an LLM-written program (BC + DAgger).

``carom-imitate --teacher data/results/codegen_arena/claude/p4_simulate/best.py
--rules arena --loss mse --out runs/E11_dodger_mse``
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import argparse
import json
import logging
from pathlib import Path

import torch

from carom.env.config import EnvConfig, arena_config
from carom.env.maps import load_maps
from carom.env.obs import obs_layout
from carom.eval.controllers import NetController
from carom.eval.dodge import dodge_rate
from carom.models import ModelConfig, build_model
from carom.rl.checkpoint import save_policy
from carom.rl.imitation import ImitationConfig, agreement, collect, train_student

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    """Run the DAgger rounds and save ``final.pt`` plus per-round statistics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--rules", choices=["classic", "arena"], default="arena")
    parser.add_argument("--loss", choices=["mse", "ce"], default="mse")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--envs", type=int, default=128)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--model", default="entity_gru")
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--eval-drills", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.manual_seed(args.seed)
    cfg = arena_config(EnvConfig()) if args.rules == "arena" else EnvConfig()
    ic = ImitationConfig(loss=args.loss, rounds=args.rounds, envs=args.envs, steps=args.steps,
                         chunk=args.chunk, epochs=args.epochs)
    model_cfg = ModelConfig(name=args.model, hidden=args.hidden)
    model = build_model(model_cfg, obs_layout(cfg))
    code, maps = args.teacher.read_text(), load_maps("train")
    dataset, rounds = None, []
    for r in range(ic.rounds):
        # 1. collect: the teacher drives a beta share of the episodes (all of them in round 0:
        #    plain behaviour cloning), the student the rest; every step is labelled with the
        #    teacher's action (DAgger)
        beta = ic.beta_decay ** r
        new = collect(code, model if r else None, beta, cfg, maps, ic, seed=args.seed + r)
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
    # 4. save the student, then test it on the standard dodge drills
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {"algo": "imitation", "loss": args.loss, "teacher": str(args.teacher),
            "rules": args.rules, "rounds": ic.rounds, "tag": args.out.name}
    save_policy(args.out / "final.pt", model, model_cfg, meta, env_cfg=cfg)
    dodge = dodge_rate(NetController(model.eval(), "dodger", deterministic=True),
                       load_maps("test_id"), cfg, args.eval_drills, args.seed, "cpu")
    (args.out / "rounds.json").write_text(json.dumps({"rounds": rounds, "dodge": dodge},
                                                     indent=2) + "\n")
    logger.info("dodge test: %s", dodge)


if __name__ == "__main__":
    main()
