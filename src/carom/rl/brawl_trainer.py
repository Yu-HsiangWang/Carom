"""Self-play PPO for Arena v2: seven-tank deathmatches where kills are points.

One policy drives every tank (shared weights), except that in ``opponent_frac`` of the arenas
``opponent_tanks`` tanks are driven by a frozen opponent, either a ``league`` net or one of the
run's own snapshots; this keeps the learner from overfitting to itself and measures progress.
With ``system0`` on, the System 0 dodge (``env/system0.py``) and optionally aim
(``env/aim.py``) edit every tank's keys right before each arena step, as part of the
environment; PPO still learns from the network's own sampled actions. Runs warm-start from an
Arena v1 or v2 checkpoint and use the same PPO update, rollout buffer and checkpoint
format as the other runs, so ``load_policy`` serves the result to the web app.
"""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import copy
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import torch

from carom.env.aim import aim_actions
from carom.env.brawl import BrawlArena, BrawlReward, BrawlStep
from carom.env.brawl_maps import BRAWL_MAP_PATH
from carom.env.config import arena2_config
from carom.env.drills import DrillConfig
from carom.env.maps import load_maps
from carom.env.system0 import DodgeShield, Kernels, compiled_kernels
from carom.models import ModelConfig, PolicyNet, build_model
from carom.models.entity_gru2 import EntityGRU2, warm_start_from_v1
from carom.rl.buffer import RolloutBuffer
from carom.rl.checkpoint import load_policy, save_policy
from carom.rl.gae import compute_gae
from carom.rl.ppo import PPOConfig, PPOUpdater
from carom.rl.schedule import linear_anneal
from carom.utils.metrics_log import MetricsLogger

logger = logging.getLogger(__name__)
SYSTEM0_MODES = ("off", "dodge", "aim")


def _default_model() -> ModelConfig:
    """The Arena v2 network (``BrawlTrainConfig.model`` default)."""
    return ModelConfig(name="entity_gru2")


def _default_ppo() -> PPOConfig:
    """PPO settings with 16 minibatches per epoch (``BrawlTrainConfig.ppo`` default)."""
    return PPOConfig(num_minibatches=16)


@dataclass(frozen=True)
class BrawlTrainConfig:
    """One Arena v2 training run."""

    run_dir: Path
    total_steps: int = 300_000_000  # agent-steps (every tank's step counts)
    num_envs: int = 1024  # parallel arenas
    seed: int = 0
    device: str = "cuda"
    warm_start: str | None = None  # checkpoint to start from (Arena v1 or v2)
    reward: BrawlReward = field(default_factory=BrawlReward)
    anneal_frac: float = 0.5  # hit shaping fades to zero over this share of the run
    opponent_frac: float = 0.25  # share of arenas with frozen opponents in them
    opponent_tanks: int = 3  # tanks per such arena that the opponent drives
    opponent_groups: int = 1  # opponent arenas split into groups that draw opponents separately
    league: tuple[str, ...] = ()  # fixed league opponents (System 0 training: final Arena v2 nets)
    league_prob: float = 0.5  # chance a group draws a league net instead of an own snapshot
    snapshot_every: int = 25  # iterations between snapshots of the learner into the pool
    pool_size: int = 8  # most snapshots kept (the starting policy always stays)
    save_every: int = 25  # iterations between latest.pt saves
    items: bool = False  # power-ups in the arena
    drill_every: float = 0.0  # seconds between dodge drills per tank (0 = off; Arena v2 stage 3)
    system0: str = "off"  # "dodge" = System 0 dodges for every tank, "aim" = dodge + aim
    env_overrides: dict[str, Any] = field(default_factory=dict)  # EnvConfig field overrides
    model: ModelConfig = field(default_factory=_default_model)
    ppo: PPOConfig = field(default_factory=_default_ppo)


class BrawlTrainer:
    """Runs one Arena v2 training configuration end to end."""

    def __init__(self, tc: BrawlTrainConfig) -> None:
        self.tc = tc
        torch.manual_seed(tc.seed)
        self.device = torch.device(tc.device)
        self.run_dir = Path(tc.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        # Environment: Arena v2 rules on the brawl map bank, with optional dodge drills
        self.env_cfg = replace(arena2_config(), items=tc.items, **tc.env_overrides)
        maps = load_maps("train", path=BRAWL_MAP_PATH)
        drills = DrillConfig(every=tc.drill_every) if tc.drill_every > 0 else None
        self.arena = BrawlArena(self.env_cfg, maps, tc.num_envs, self.device, tc.seed, tc.reward,
                                drills=drills)
        if tc.system0 not in SYSTEM0_MODES:
            raise ValueError(f"system0 must be one of {SYSTEM0_MODES}, not {tc.system0!r}")
        if tc.system0 != "off" and self.env_cfg.dr_enabled:
            raise ValueError("system0 plans with exact physics: train it with dr_enabled=False "
                             "(--exact)")
        self.shield: DodgeShield | None = None
        if tc.system0 != "off":
            kernels = compiled_kernels() if self.device.type == "cuda" else Kernels()
            self.shield = DodgeShield(self.env_cfg, self.arena.icfg, kernels=kernels)
        # Policy: a fresh network, or the warm-start checkpoint's (v1 weights are mapped)
        warm = self._read(tc.warm_start)
        if warm:
            self.model_cfg = replace(ModelConfig(**warm["model_cfg"]), name="entity_gru2")
        else:
            self.model_cfg = tc.model
        net = build_model(self.model_cfg, self.arena.layout)  # type: ignore[arg-type]
        self.model: PolicyNet = net.to(self.device)
        notes = self._warm_start(warm) if warm else []
        n, k = tc.num_envs, self.arena.n_tanks
        self.rows = n * k  # agent rows: tank j of arena i is row i * k + j
        self.total_iters = max(1, math.ceil(tc.total_steps / (tc.ppo.rollout_len * self.rows)))
        self.updater = PPOUpdater(self.model, tc.ppo, self.total_iters, tc.seed)
        self.pool: list[PolicyNet] = [self._frozen()]
        self.league: list[PolicyNet] = []
        for path in tc.league:
            self.league.append(self._load_frozen(path))
        # Opponent seats: the first opponent_tanks tanks of the first opponent_frac arenas
        self.opp_arenas = round(tc.opponent_frac * n)
        mask = torch.zeros(n, k, dtype=torch.bool, device=self.device)
        mask[: self.opp_arenas, : tc.opponent_tanks] = True
        self.learn_rows = (~mask.view(-1)).nonzero().squeeze(1)
        # The opponent arenas form groups; each group draws its own opponent every match
        self.group_arenas = list(torch.arange(self.opp_arenas, device=self.device).tensor_split(
            tc.opponent_groups))
        seats = torch.arange(tc.opponent_tanks, device=self.device)
        self.group_rows: list[torch.Tensor] = []  # the agent rows of each group's seats
        for arenas in self.group_arenas:
            self.group_rows.append((arenas.unsqueeze(1) * k + seats).reshape(-1))
        self.state = self.model.initial_state(self.rows, self.device)  # learner memory
        self.opp_state = self.model.initial_state(self.rows, self.device)  # opponents' memory
        self.obs, self.priv = self.arena.reset()
        self.starts = torch.ones(self.rows, dtype=torch.bool, device=self.device)
        self.metrics = MetricsLogger(self.run_dir)
        self.it = 0
        self.gen = torch.Generator().manual_seed(tc.seed)  # opponent draws
        self.drawn: list[tuple[str, int]] = []
        self.opponents: list[PolicyNet] = []
        self._draw()
        # config.json: every setting, plus the environment and model configs it led to
        cfg_dump = asdict(tc)
        cfg_dump["run_dir"] = str(tc.run_dir)
        cfg_dump["env_cfg"] = asdict(self.env_cfg)
        cfg_dump["model_cfg"] = asdict(self.model_cfg)
        cfg_dump["total_iters"] = self.total_iters
        (self.run_dir / "config.json").write_text(json.dumps(cfg_dump, indent=2, default=str))
        self._event({"event": "start", "warm_start": tc.warm_start, "partial_params": notes})

    @staticmethod
    def _read(path: str | None) -> dict[str, Any] | None:
        """The checkpoint payload at ``path`` (None without a warm start)."""
        return None if path is None else torch.load(Path(path), map_location="cpu",
                                                    weights_only=False)

    def _warm_start(self, payload: dict[str, Any]) -> list[str]:
        """Load warm-start weights; returns the parameters a v1 checkpoint filled only partly."""
        if payload["model_cfg"]["name"] == "entity_gru2":
            self.model.load_state_dict(payload["state_dict"])
            return []
        assert isinstance(self.model, EntityGRU2)
        return warm_start_from_v1(self.model, payload["state_dict"])

    def _frozen(self) -> PolicyNet:
        """A frozen copy of the current policy (a snapshot for the pool)."""
        snap = copy.deepcopy(self.model).eval()
        for p in snap.parameters():
            p.requires_grad_(False)
        return snap

    def _load_frozen(self, path: str) -> PolicyNet:
        """A league opponent from its checkpoint; it must carry the learner's state size."""
        net, _ = load_policy(path, self.device)
        if net.state_dim != self.model.state_dim:
            raise ValueError(f"league net {path} has state size {net.state_dim}, "
                             f"the learner {self.model.state_dim}")
        for p in net.parameters():
            p.requires_grad_(False)
        return net.eval()

    def _draw(self) -> None:
        """Each group's opponent for the next match: a league net with ``league_prob`` (when
        there is a league), else one of the run's own snapshots."""
        self.drawn = []
        for _ in self.group_rows:
            if self.league and float(torch.rand(1, generator=self.gen)) < self.tc.league_prob:
                pick = int(torch.randint(len(self.league), (1,), generator=self.gen))
                self.drawn.append(("league", pick))
            else:
                self.drawn.append(("snap", int(torch.randint(len(self.pool), (1,),
                                                             generator=self.gen))))
        self.opponents = []
        for kind, i in self.drawn:
            if kind == "league":
                self.opponents.append(self.league[i])
            else:
                self.opponents.append(self.pool[i])

    def _event(self, payload: dict[str, Any]) -> None:
        """Append one event to events.jsonl."""
        with (self.run_dir / "events.jsonl").open("a") as f:
            row: dict[str, Any] = {"it": self.it, "time": time.time()}
            row.update(payload)
            f.write(json.dumps(row) + "\n")

    # ------------------------------------------------------------------ rollout
    def collect(self) -> tuple[RolloutBuffer, dict[str, float]]:
        """One rollout of ``rollout_len`` steps for the learner rows.

        Returns:
            buf, tallies: the finalized rollout buffer of the learner rows, and statistics of
            the matches that ended (plus System 0 activity counts when it is on).
        """
        ppo = self.tc.ppo
        layout, n, k = self.arena.layout, self.tc.num_envs, self.arena.n_tanks
        learner_rows = self.learn_rows
        buf = RolloutBuffer(ppo.rollout_len, len(learner_rows), layout.dim, layout.priv_dim,
                            self.model.state_dim, ppo.chunk_len, self.device)
        amp = torch.autocast(self.device.type, dtype=torch.bfloat16,
                             enabled=ppo.bf16 and self.device.type == "cuda")
        tallies: dict[str, float] = {}
        s0_changed = torch.zeros((), device=self.device)
        s0_vetoed = torch.zeros((), device=self.device)
        for t in range(ppo.rollout_len):
            obs = self.obs.view(self.rows, layout.dim)
            priv = self.priv.view(self.rows, layout.priv_dim)
            # 1. the learner samples actions for its tanks and advances its recurrent state
            before = self.state[learner_rows]
            with amp, torch.no_grad():
                a, logp, v, new = self.model.act(obs[learner_rows], priv[learner_rows], before,
                                                 self.starts[learner_rows])
            self.state[learner_rows] = new.float()
            actions = torch.zeros(self.rows, 4, dtype=torch.long, device=self.device)
            actions[learner_rows] = a
            # 2. each opponent group's frozen net drives its seats
            for rows, opponent in zip(self.group_rows, self.opponents):
                if not len(rows):
                    continue
                with amp, torch.no_grad():
                    oa, _, _, onew = opponent.act(obs[rows], priv[rows], self.opp_state[rows],
                                                  self.starts[rows])
                actions[rows] = oa
                self.opp_state[rows] = onew.float()
            # 3. System 0 edits every tank's keys right before the step
            step_actions = actions.view(n, k, 4)
            if self.shield is not None:
                step_actions, changed, vetoed = self._system0(step_actions)
                s0_changed += changed.view(-1)[learner_rows].sum()
                s0_vetoed += vetoed.view(-1)[learner_rows].sum()
            # 4. step the arenas; the buffer keeps the network's own sample ``a``
            res = self.arena.step(step_actions)
            done = res.done.repeat_interleave(k)
            buf.store(t, obs[learner_rows], priv[learner_rows], a, logp.float(), v.float(),
                      res.reward.view(self.rows)[learner_rows], done[learner_rows],
                      self.starts[learner_rows], before if t % ppo.chunk_len == 0 else None)
            # 5. finished matches: tally them and draw the opponents of the next match
            if bool(res.done.any()):
                self._tally(tallies, res)
                self._draw()  # the next match's opponents; ``starts`` clears their memory
                if self.shield is not None:
                    self.shield.reset(res.done)
            self.obs, self.priv, self.starts = res.obs, res.priv, done
        # Bootstrap with the value of the observation after the last step, then run GAE.
        obs = self.obs.view(self.rows, layout.dim)
        priv = self.priv.view(self.rows, layout.priv_dim)
        with amp, torch.no_grad():
            _, _, last_value, _ = self.model.act(obs[learner_rows], priv[learner_rows],
                                                 self.state[learner_rows].clone(),
                                                 self.starts[learner_rows])
        buf.advantages, buf.returns = compute_gae(buf.rewards, buf.values, buf.dones,
                                                  last_value.float(), ppo.gamma, ppo.gae_lambda)
        if self.shield is not None:
            tallies["s0_changed"] = float(s0_changed)
            tallies["s0_vetoed"] = float(s0_vetoed)
        return buf, tallies

    def _system0(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """System 0 on the actions ``[N, K, 4]`` about to be stepped: the dodge, then (``aim``)
        the turret and trigger. Returns the actions to step, whose drive or turn changed, and
        whose volley was held while it could have fired."""
        state, cfg = self.arena.state, self.env_cfg
        assert self.shield is not None
        out, changed = self.shield(state, actions, self.arena.items if cfg.items else None)
        vetoed = torch.zeros_like(changed)
        if self.tc.system0 == "aim":
            out, vetoed = aim_actions(state, cfg, out, held=self.arena.items.held if cfg.items
                                      else None)
            vetoed = vetoed & (state.reload <= cfg.dt)  # held only if the gun was ready to fire
        return out, changed, vetoed

    def _tally(self, tallies: dict[str, float], res: BrawlStep) -> None:
        """Add the statistics of the matches that just ended to ``tallies``."""
        ep, done = res.episode, res.done
        k = self.arena.n_tanks

        def add(key: str, value: float) -> None:
            tallies[key] = tallies.get(key, 0.0) + value

        add("matches", float(done.sum()))
        add("kills", float(ep.kills[done].sum()))
        add("self_kills", float(ep.self_kills[done].sum()))
        add("points", float(ep.points[done].sum()))
        add("shots", float(ep.shots[done].sum()))
        add("deaths", float(ep.deaths[done].sum()))
        add("pickups", float(ep.pickups[done].sum()))
        add("still_steps", float(ep.still_steps[done].sum()))
        add("alive_steps", float(ep.alive_steps[done].sum()))
        add("drill_volleys", float(ep.drill_volleys[done].sum()))
        add("drill_hits", float(ep.drill_hits[done].sum()))
        add("drill_deaths", float(ep.drill_deaths[done].sum()))
        # Results against the frozen opponents: seats [0, t) are theirs, [t, k) the learner's.
        t = self.tc.opponent_tanks
        for g in range(len(self.group_arenas)):
            kind = self.drawn[g][0]  # "league" or "snap"
            arenas = self.group_arenas[g]
            opp = torch.zeros_like(done)
            opp[arenas] = True
            opp &= done  # this group's arenas whose match just ended
            if not bool(opp.any()):
                continue
            points = ep.points[opp]
            add(f"vs_{kind}_matches", float(opp.sum()))
            add(f"vs_{kind}_margin", float(points[:, t:].mean(1).sum()
                                           - points[:, :t].mean(1).sum()))
            win = ep.winner[opp]
            add(f"vs_{kind}_wins", float(((win >= t) & (win < k)).sum()))

    # ------------------------------------------------------------------ training
    def train(self) -> Path:
        """Train to the step budget; returns the final checkpoint."""
        tc = self.tc
        fracs = set()  # iterations at 25%, 50% and 75% of the run get a checkpoint
        for fraction in (0.25, 0.5, 0.75):
            fracs.add(round(fraction * self.total_iters))
        while self.it < self.total_iters:
            t0 = time.perf_counter()
            # 1. collect a rollout
            buf, tallies = self.collect()
            t_collect = time.perf_counter() - t0
            # 2. PPO update
            upd = self.updater.update(buf, self.it)
            # 3. fade the hit shaping linearly to zero over anneal_frac of the run
            self.arena.shaping_weight = linear_anneal(self.it + 1, self.total_iters, 1.0, 0.0,
                                                      frac=tc.anneal_frac)
            self.it += 1
            # 4. snapshot the learner into the pool
            if self.it % tc.snapshot_every == 0:
                self.pool.append(self._frozen())
                if len(self.pool) > tc.pool_size:
                    self.pool.pop(1)  # keep the starting policy as an anchor
            # 5. log metrics and save checkpoints
            dt = time.perf_counter() - t0
            self.metrics.log(self.it, self._metrics(tallies, upd, dt, t_collect))
            if self.it % tc.save_every == 0:
                self._save(self.run_dir / "latest.pt")
            if self.it in fracs:
                self._save(self.run_dir / f"ckpt_it{self.it:05d}.pt")
        final = self.run_dir / "final.pt"
        self._save(final)
        self._event({"event": "done", "iters": self.it})
        return final

    def _metrics(self, tallies: dict[str, float], upd: dict[str, float], dt: float,
                 t_collect: float) -> dict[str, float]:
        """One row of metrics.csv: speed, per-tank rates over the matches that ended, results
        against the frozen opponents, System 0 activity, and the PPO statistics (``ppo/``)."""
        steps = self.tc.ppo.rollout_len * self.rows
        matches = max(tallies.get("matches", 0.0), 1.0)
        seconds = self.env_cfg.max_steps * self.env_cfg.action_repeat / self.env_cfg.physics_hz
        minutes = seconds / 60.0  # length of a match
        tanks = matches * self.arena.n_tanks
        kills = tallies.get("kills", 0.0)
        self_kills = tallies.get("self_kills", 0.0)
        volleys = tallies.get("drill_volleys", 0.0)
        # deaths and K/D count fights only, so runs with and without drills compare
        fight_deaths = tallies.get("deaths", 0.0) - tallies.get("drill_deaths", 0.0)
        out = {
            "agent_steps": float(self.it * steps),
            "agent_steps_per_s": steps / dt,
            "collect_frac": t_collect / dt,
            "shaping_weight": self.arena.shaping_weight,
            "matches": tallies.get("matches", 0.0),
            "kills_per_tank_min": kills / tanks / minutes,
            "self_kill_share": self_kills / max(kills + self_kills, 1.0),
            "points_per_tank": tallies.get("points", 0.0) / tanks,
            "shots_per_tank": tallies.get("shots", 0.0) / tanks,
            "deaths_per_tank_min": fight_deaths / tanks / minutes,
            "kd": kills / max(fight_deaths, 1.0),
            "pickups_per_tank_min": tallies.get("pickups", 0.0) / tanks / minutes,
            "still_frac": (tallies.get("still_steps", 0.0)
                           / max(tallies.get("alive_steps", 0.0), 1.0)),
            "drills_per_tank_min": volleys / tanks / minutes,
            "drill_hits_per_volley": tallies.get("drill_hits", 0.0) / max(volleys, 1.0),
            "drill_deaths_per_tank_min": tallies.get("drill_deaths", 0.0) / tanks / minutes,
        }
        for kind in ("snap", "league"):
            vs = tallies.get(f"vs_{kind}_matches", 0.0)
            if vs:
                out[f"vs_{kind}_margin"] = tallies[f"vs_{kind}_margin"] / vs
                out[f"vs_{kind}_win"] = tallies[f"vs_{kind}_wins"] / vs
        if "s0_changed" in tallies:
            learner_steps = float(self.tc.ppo.rollout_len * len(self.learn_rows))
            out["s0_changed_frac"] = tallies["s0_changed"] / learner_steps
            out["s0_vetoed_frac"] = tallies["s0_vetoed"] / learner_steps
        for key, value in upd.items():
            out[f"ppo/{key}"] = float(value)
        return out

    def _save(self, path: Path) -> None:
        """Save the policy in the shared checkpoint format."""
        meta = {"run": self.run_dir.name, "iter": self.it,
                "agent_steps": self.it * self.tc.ppo.rollout_len * self.rows,
                "warm_start": self.tc.warm_start, "reward": asdict(self.tc.reward)}
        save_policy(path, self.model, self.model_cfg, meta, self.env_cfg)
