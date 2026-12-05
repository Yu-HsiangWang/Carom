"""Counterfactual interventions on a trained policy: change what it sees or remembers and
measure what changes.

- mask the enemy token right after it appears (does the agent react to what it sees?),
- reset the recurrent memory periodically (does memory matter for winning?),
- mirror the observation (is behaviour left-right consistent?).
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from typing import Any

import torch

from carom.agents.scripted import make_bot
from carom.env.arena import TankArena
from carom.env.obs import ObsLayout
from carom.eval.controllers import NetController, ScriptedController
from carom.eval.match import play_matches
from carom.models import FactorizedCategorical, PolicyNet
from carom.rl.checkpoint import load_policy

# Observation indices negated by a reflection across the hull's x-axis.
_PROPRIO_NEG = (4, 5, 8, 9)  # yaw rate, sin(turret), y, sin(heading)
_ENEMY_NEG = (1, 3, 5)  # local dy, sin(rel heading), sin(rel turret)
_SHELL_NEG = (1, 3)  # local y, local vy
_PRIV_NEG = (1, 3, 5)  # the same enemy entries in the privileged input


def mirror_obs(obs: torch.Tensor, layout: ObsLayout) -> torch.Tensor:
    """Reflect egocentric observations ``[..., D]`` left-right (an involution)."""
    out = obs.clone()
    # 1. own state: negate the left-right components
    for i in _PROPRIO_NEG:
        out[..., layout.proprio.start + i] *= -1
    # 2. lidar: beam k (at angle 2 pi k / n_beams from the heading) swaps with beam -k
    lidar = obs[..., layout.lidar].reshape(*obs.shape[:-1], layout.n_beams, 2)
    idx = (-torch.arange(layout.n_beams)) % layout.n_beams  # beam k <-> beam -k
    out[..., layout.lidar] = lidar[..., idx, :].reshape(*obs.shape[:-1], -1)
    # 3. enemy token and every shell token: negate the left-right components
    for i in _ENEMY_NEG:
        out[..., layout.enemy.start + i] *= -1
    shells = out[..., layout.shells].reshape(*obs.shape[:-1], layout.n_shells, -1)
    for i in _SHELL_NEG:
        shells[..., i] *= -1
    out[..., layout.shells] = shells.reshape(*obs.shape[:-1], -1)
    return out


def mirror_priv(priv: torch.Tensor) -> torch.Tensor:
    """Reflect the privileged critic input the same way."""
    out = priv.clone()
    for i in _PRIV_NEG:
        out[..., i] *= -1
    return out


def mirror_actions(actions: torch.Tensor) -> torch.Tensor:
    """Swap left/right for the turn and turret heads (0 <-> 2)."""
    out = actions.clone()
    for head in (1, 2):
        out[..., head] = 2 - actions[..., head]
    return out


class InterventionController(NetController):
    """NetController that edits its own observations or memory.

    ``mode``: ``"mask_enemy"`` hides the enemy token for ``k`` steps after each
    new sighting; ``"reset_memory"`` zeroes the recurrent state every ``k`` steps.
    """

    def __init__(self, model: PolicyNet, name: str, mode: str, k: int) -> None:
        super().__init__(model, name)
        self.mode, self.k = mode, k
        self.t = 0  # steps taken
        self.since_sighting: torch.Tensor | None = None  # per arena: steps since the sighting
        self.was_visible: torch.Tensor | None = None  # per arena: enemy visible last step?

    def act(
        self,
        arena: TankArena,
        side: int,
        obs: torch.Tensor,
        priv: torch.Tensor,
        starts: torch.Tensor,
    ) -> torch.Tensor:
        layout = self.model.layout
        self.t += 1
        if self.mode == "reset_memory" and self.state is not None and self.t % self.k == 0:
            starts = torch.ones_like(starts)  # an episode start resets the recurrent state
        if self.mode == "mask_enemy":
            visible = obs[:, layout.enemy_mask] > 0.5
            if self.since_sighting is None or self.was_visible is None:
                self.since_sighting = torch.full_like(visible, self.k, dtype=torch.long)
                self.was_visible = torch.zeros_like(visible)
            # 1. a new sighting (visible now, not on the last step) restarts the count at 0
            new_sighting = visible & ~self.was_visible
            self.since_sighting = torch.where(new_sighting, torch.zeros_like(self.since_sighting),
                                              self.since_sighting + 1)
            self.since_sighting[starts] = self.k  # nothing is hidden on an episode's first step
            self.was_visible = visible
            # 2. hide the enemy during the first k steps after the sighting
            hide = visible & (self.since_sighting < self.k)
            obs = obs.clone()
            obs[hide, layout.enemy] = 0.0
            obs[hide, layout.enemy_mask] = 0.0
        return super().act(arena, side, obs, priv, starts)


@torch.no_grad()
def action_kl(model: PolicyNet, obs: torch.Tensor, priv: torch.Tensor, state: torch.Tensor,
              starts: torch.Tensor, edited: torch.Tensor) -> torch.Tensor:
    """Per-sample KL(policy | obs || policy | edited obs) for one step.

    The policy is a product of independent heads, so the KL is the sum over the heads of
    sum_a p(a) (log p(a) - log q(a)).
    """
    logits = model(obs.unsqueeze(0), priv.unsqueeze(0), state, starts.unsqueeze(0)).logits[0]
    logits_edited = model(edited.unsqueeze(0), priv.unsqueeze(0), state,
                          starts.unsqueeze(0)).logits[0]
    p, q = FactorizedCategorical(logits), FactorizedCategorical(logits_edited)
    head_kls = []  # one KL per action head, each of shape [B]
    for lp, lq in zip(p.logp, q.logp):
        head_kls.append((lp.exp() * (lp - lq)).sum(-1))
    return sum(head_kls)  # type: ignore[return-value]


def summarize(values: dict[str, list[float]]) -> dict[str, Any]:
    """Mean of each list (helper for reports)."""
    means: dict[str, Any] = {}
    for key, v in values.items():
        if v:
            means[key] = sum(v) / len(v)
        else:
            means[key] = None
    return means


def _score(r: Any) -> float:
    """Score of controller ``a`` in a MatchResult: win 1, draw 1/2, loss 0."""
    return (r.wins_a + 0.5 * r.draws) / max(1, r.games)


@torch.no_grad()
def counterfactual_suite(agent_ckpt: Any, opponent: str, maps: torch.Tensor, cfg: Any,
                         n_games: int, device: str | torch.device, seed: int = 0) -> dict[str, Any]:
    """Win-rate effects of masking the enemy / wiping memory, plus the action KL caused
    by hiding a visible enemy and left-right mirror consistency.

    Returns:
        The agent's score against ``opponent`` as it is (``baseline``), with the enemy hidden
        for 15 steps after each sighting (``mask_enemy_15``) and with its memory wiped every 30
        steps (``reset_memory_30``); ``kl_enemy_hidden``, the mean action KL when a visible
        enemy is hidden; and ``mirror_agreement``, the fraction of steps on which the mirrored
        observation gives the mirrored action.
    """
    model, _ = load_policy(agent_ckpt, device)
    half = n_games // 2

    def vs(ctrl: NetController) -> float:
        """Score of ``ctrl`` against a fresh copy of the opponent."""
        bot = ScriptedController(make_bot(opponent, cfg, half, device, seed=1), opponent)
        return _score(play_matches(ctrl, bot, maps, n_games, cfg, device, seed))

    # 1. win-rate effects of the two interventions
    masked = InterventionController(model, "agent", "mask_enemy", 15)
    wiped = InterventionController(model, "agent", "reset_memory", 30)
    out: dict[str, Any] = {"opponent": opponent, "games": n_games,
                           "baseline": vs(NetController(model, "agent")),
                           "mask_enemy_15": vs(masked), "reset_memory_30": vs(wiped)}
    # 2. one 400-step rollout in 128 arenas with the agent acting deterministically; at each
    #    step, also ask the same network what it would do with the enemy hidden, and (with a
    #    memory of its own) what it does in the mirrored world
    arena = TankArena(cfg, maps, 128, device, seed=seed)
    layout = arena.layout
    obs, priv = arena.reset()
    bot = make_bot(opponent, cfg, 128, device, seed=2)
    state = model.initial_state(128, arena.device)
    state_mirror = model.initial_state(128, arena.device)
    starts = torch.ones(128, dtype=torch.bool, device=arena.device)
    kls, agree = [], []
    for _ in range(400):
        my_obs, my_priv = obs[:, 0], priv[:, 0]
        visible = my_obs[:, layout.enemy_mask] > 0.5
        # 2a. KL between the action distributions with and without the visible enemy
        if bool(visible.any()):
            hidden = my_obs.clone()
            hidden[:, layout.enemy] = 0.0
            hidden[:, layout.enemy_mask] = 0.0
            kls.append(action_kl(model, my_obs, my_priv, state, starts, hidden)[visible])
        # 2b. does the mirrored observation give the mirror image of the agent's action?
        action, _, _, state = model.act(my_obs, my_priv, state, starts, deterministic=True)
        action_mirror, _, _, state_mirror = model.act(mirror_obs(my_obs, layout),
                                                      mirror_priv(my_priv), state_mirror,
                                                      starts, True)
        agree.append((mirror_actions(action_mirror) == action).all(-1).float())
        # 2c. step the arena with the agent's real action against the bot
        step = arena.step(torch.stack([action, bot.act(arena.state, 1)], dim=1))
        bot.reset(step.done)
        obs, priv, starts = step.obs, step.priv, step.done
    out["kl_enemy_hidden"] = float(torch.cat(kls).mean()) if kls else None
    out["mirror_agreement"] = float(torch.cat(agree).mean())
    return out
