"""Dodger under Arena v2 rules: DAgger data from an LLM-written teacher program in
seven-tank matches. Tank slot 0 follows the teacher in a ``beta`` share of matches and the
student otherwise, and the teacher labels every step; the other slots are network opponents
(or idle when none are given). Training reuses ``imitation.train_student``."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import torch

from carom.agents.codegen.controller import CodeController
from carom.env.actions import IDLE_ACTION
from carom.env.brawl import BrawlArena
from carom.env.config import EnvConfig
from carom.eval.brawl_match import net_controller
from carom.models import PolicyNet
from carom.rl.imitation import Demos, ImitationConfig


@torch.no_grad()
def collect_v2(code: str, student: PolicyNet | None, beta: float, cfg: EnvConfig,
               maps: torch.Tensor, ic: ImitationConfig, seed: int,
               opponents: list[str]) -> Demos:
    """``ic.steps`` steps in ``ic.envs`` seven-tank arenas, recording slot 0.

    Arguments as in ``imitation.collect``; ``opponents`` names the checkpoints that take
    turns driving the other slots (idle tanks when empty).
    """
    n, gen = ic.envs, torch.Generator().manual_seed(seed)
    arena = BrawlArena(cfg, maps, n, "cpu", seed=seed)
    obs, priv = arena.reset()
    k = arena.n_tanks
    teacher = CodeController(code, "teacher", n)
    others = []  # slots 1..k-1 take turns over the opponent checkpoints
    if opponents:
        for i in range(1, k):
            others.append(net_controller(opponents[(i - 1) % len(opponents)], f"opp{i}"))
    state = student.initial_state(n, "cpu") if student is not None else torch.zeros(n, 0)
    starts = torch.ones(n, dtype=torch.bool)
    lead = torch.rand(n, generator=gen) < beta
    rec_obs, rec_starts, rec_labels, teacher_steps = [], [], [], 0
    idle = torch.tensor(IDLE_ACTION).repeat(n, 1)
    try:
        for _ in range(ic.steps):
            # 1. new matches draw slot 0's driver; the teacher labels every state
            lead = torch.where(starts, torch.rand(n, generator=gen) < beta, lead)
            label = teacher.act(arena, 0, obs[:, 0], priv[:, 0], starts).long()  # type: ignore[arg-type]
            action = label
            if student is not None:
                a, _, _, state = student.act(obs[:, 0], priv[:, 0], state, starts)
                action = torch.where(lead.unsqueeze(1), label, a)
                teacher_steps += int(lead.sum())
            else:
                teacher_steps += n
            # 2. the other slots: network opponents, or idle tanks
            rest = []
            for i, c in enumerate(others):
                rest.append(c.act(arena, i + 1, obs[:, i + 1], priv[:, i + 1], starts))  # type: ignore[arg-type]
            if not rest:
                rest = [idle] * (k - 1)
            step = arena.step(torch.stack([action] + rest, dim=1))
            # 3. record slot 0's step with the teacher's label
            rec_obs.append(obs[:, 0].clone())
            rec_starts.append(starts.clone())
            rec_labels.append(label)
            obs, priv, starts = step.obs, step.priv, step.done.clone()
            for c in others:
                c.reset(starts)
    finally:
        teacher.close()
    return Demos(torch.stack(rec_obs), torch.stack(rec_starts), torch.stack(rec_labels),
                 teacher_steps / (n * ic.steps))
