# Carom — Design

*Working title. Date: 2026-11-28. Status: draft for approval.*
*Course: ECE386/CS372 final project. Due Fri 2026-12-04; target: code, experiments, and docs done Mon 2026-11-30.*

## 1. Intent

The user wants the final project to score the maximum 103 points. That means maxing the ML category (capped at 73, at most 15 claims), Following Directions (15), and Cohesion (15). They chose an RL game-playing project: a two-robot tank arena trained by **self-play RL instead of LLM agents**. The cohesion rubric penalizes "point collecting", so every component must serve one research question.

**Research question.** Self-play agents can look strong yet hide blind spots that a targeted opponent can exploit. Gleave et al. (ICLR 2020) trained adversarial policies that beat the self-play sumo agents of Bansal et al. (ICLR 2018). Wang et al. (ICML 2023) beat superhuman KataGo with an adversarial policy, and a human amateur then reproduced the trick by hand. Our question:

> *Which self-play training scheme produces robot-tank policies that are hardest to exploit and that generalize best to unseen maps, unseen opponents (classical planners, plus a small human play-test), and perturbed dynamics? And what do those policies actually learn?*

README pitch: *"Robot tanks learn to duel by playing against themselves. We measure which training recipe produces players with the fewest exploitable blind spots."*

## 2. Goals, non-goals, anti-goals

**Goals**
- G1. A GPU-vectorized custom 1v1 tank-duel environment: differential-drive robots, lidar, fog of war, ricocheting shells, procedurally generated maps. Gymnasium-compatible API.
- G2. Recurrent PPO written from scratch, plus four self-play schemes: naive, fictitious, prioritized fictitious, and an AlphaStar-style league.
- G3. Evaluation that measures the research question directly:
  - exploitability, measured by training best-response exploiters;
  - Bradley–Terry Elo from round-robin tournaments;
  - generalization to held-out maps, opponents, and dynamics.
- G4. Understanding: architecture comparison, ablations, error analysis, and interpretability (linear probes, counterfactual interventions, sparse autoencoder).
- G5. A playable web app where humans play against the trained agents. Human games are a small, clearly labeled qualitative check of the champion and agents at several Elo tiers. They are not a comparison of the self-play schemes, which would need blinded random assignment and dozens of games per scheme.
- G6. All course deliverables: README, SETUP, ATTRIBUTION, requirements, notebooks, figures, video scripts plus gameplay footage, and a self-assessment draft.

**Non-goals:** LLMs, 3D rendering, real hardware, multi-GPU, 2v2 team play, JAX, DQN or other off-policy learners, adaptive-difficulty bandits. Public cloud hosting is optional (P2) and needs the user's account.

**Anti-goals** (these count as failure even if the project "works"):
- Components that don't serve the research question.
- Any reported number not produced by a logged run. Human-play results must come from real games.
- Copying any existing game's name, art, or look. We use an original name and flat geometric visuals.
- A self-assessment claim without a precise file, line, or notebook pointer.

## 3. Constraints

- **Time:** implementation and experiments by Mon 11-30. Tue–Thu are for videos and polish.
- **Compute:** one RTX 4090 (24 GB) on a shared Duke lab box, reached over SSH (the scripts read its address from `CAROM_REMOTE`).
  - Machine: Ubuntu 24.04, 32 CPUs, 124 GB RAM, ~526 GB free disk, Python 3.12, uv at `~/.local/bin/uv`.
  - Other lab users log in, so keep total VRAM at or below ~16 GB.
  - Work in `~/henry/tankleague` and run jobs in tmux.
- **Dev machine:** MacBook Air M3, 16 GB. CPU smoke tests only.
- **Course-mandated layout:**
  - top-level files: `README.md`, `SETUP.md`, `ATTRIBUTION.md`, `requirements.txt`;
  - directories: `src/`, `data/`, `models/`, `notebooks/`, `videos/`, `docs/`.
- **README sections, in order:** title + description, What it Does, Quick Start, Video Links, Evaluation, Individual Contributions.
- **Grading text:** the user supplied the full rubric and project requirements. The specifics that shape the build:
  - **Self-assessment:** the course template `../self_assessment_template.docx`, with up to 15 ML claims, each with an evidence pointer; checkboxes for categories 2 and 3; and three reflection questions.
  - **ATTRIBUTION.md** must credit all sources and give a substantive account of AI tool use: what was generated, what was modified, and what had to be debugged or reworked. So we keep a running attribution log *during* the build (see §12), not reconstructed at the end.
  - **Web items:** "functional web app with UI", and "production-grade" means at least two of rate limiting, caching, monitoring, error handling, and logging. Nothing requires public hosting, so a local app qualifies.
  - **Folders:** the required folders are a minimum. An extra top-level `configs/` is fine.
  - **Video lengths** are not in the text we have. To be confirmed by the user before the scripts are cut (Monday).
- **The user's coding rules:**
  - at most ~400 lines per file;
  - type hints, docstrings, and `logging` instead of `print`;
  - a registry/factory for models, and config-driven code;
  - uv for packages, Hydra + OmegaConf for config;
  - Conventional Commits;
  - per run: fixed seeds, plus the saved resolved config, environment info, and `pip freeze`.

## 4. Approaches considered

| | Approach | Trade-off | Verdict |
|---|---|---|---|
| A | **PyTorch GPU-vectorized env + from-scratch PPO** | All state lives in CUDA tensors, with about 8k arenas stepping in parallel. One framework (PyTorch, as in the course). Earns the "Developed" tier for both the environment and the RL. Throughput is high enough for several seeds, ablations, and exploiters. Cost: vectorized collisions and raycasts must be written by hand. | **Chosen** |
| B | JAX end to end (PureJaxRL / JaxMARL style) | Fastest, and earns the +5 "framework not covered in class" item. But jit debugging is risky in a two-day window, and the web server would need a second implementation. The rubric gain doesn't matter because the ML category is capped. | Rejected |
| C | CPU env (PettingZoo) + Stable-Baselines3 | Quickest to write. But it only earns the "Used" tier (5 instead of 10 points per item), and it runs 50–100× slower, so there's no budget for seeds, ablations, or exploiters. | Rejected |

**Web app.** We run the game server-side in Python: FastAPI + WebSocket, with a canvas client. The live game uses the same environment code as training. The alternative was porting the physics to JS and running the policy with ONNX in the browser. That allows static hosting, but duplicated physics risks train/play mismatch, and there's no server for logging or monitoring.

*These were the assistant's calls; the user handed over the "how".*

## 5. The game

Mechanics are fixed below. The builder may tune the numbers after playtesting.

- **Arena:** a 16×16 m grid of 1 m cells with border walls and interior obstacles. Maps are 180°-rotationally symmetric, so both sides are fair. All free cells are connected.
- **Tanks (robots):**
  - differential drive with acceleration limits; top speed 2 m/s, yaw rate 2.5 rad/s;
  - independent turret, slewing at 3 rad/s;
  - radius 0.35 m, 3 HP.
- **Shells:**
  - 6 m/s; each shell ricochets off a wall once and despawns on its second wall hit or after 2.5 s;
  - at most 3 live shells per tank, 0.5 s reload;
  - shells damage any tank, including the shooter after a bounce, which makes bank shots and self-hits part of the strategy.
- **Timing:** physics at 30 Hz, with shell sub-steps to prevent tunneling. Control at 15 Hz. Episodes last at most 60 s (900 decisions). Destroying the opponent wins; a timeout is a draw.
- **Observation** (egocentric, per agent), with fixed physical scaling to roughly [-1, 1]:
  - proprioception: HP, reload, live shells, velocity, turret angle (sin/cos), pose in the arena;
  - 32-beam 360° lidar, 10 m range, giving distance and hit class (wall or tank);
  - an **enemy token only when the enemy is in line of sight** (relative position, heading, turret, HP); otherwise masked, which makes the game partially observable;
  - up to 6 nearest shells (relative position, velocity, owner).
- **Privileged critic input** (training only): the full enemy state, visible or not. This is an asymmetric actor-critic (Pinto et al., RSS 2018).
- **Action:** factorized discrete:
  - drive {back, stop, forward};
  - turn {left, none, right};
  - turret {left, none, right};
  - fire {no, yes}.
  
  Humans use the same action space: the keyboard drives, and the turret slews toward the mouse at the same rate. This makes human-vs-agent results fair.
- **Reward:** +1 win, −1 loss, 0 draw.
  - Shaping is zero-sum: ±0.2 per hit dealt or taken.
  - The shaping weight anneals to 0 over the first half of training, so the final objective is purely winning.
  - The justification is documented in `docs/`.
- **Domain randomization** (on by default in training):
  - speed, yaw rate, and slew rate vary ±15%;
  - lidar noise with σ = 0.02;
  - 0–1 step action delay.

## 6. Data: maps and splits

A procedural generator has four map families. Three are training families: *blocks*, *rooms*, and *pillars*. The fourth, *mazes*, is held out. Maps are pre-generated from seeds and stored as uint8 arrays in `data/maps/`, with the generation script and checksums.

- **Training families:** 25,000 maps split 80/10/10 into train (20,000), val (2,500), and test-ID (2,500), with disjoint seeds.
- **Held-out family:** 2,500 maze maps (test-OOD), never seen in training.
- **Opponent split:** training only ever plays itself or its snapshots. Held-out test opponents are the scripted bots, other runs' agents, and humans.
- **How splits are used:** val maps are for checkpoint selection and hyperparameter choice. **Every reported number comes from test maps.**

## 7. Agents

**Scripted baselines** (these double as the classical motion-planning comparison):
- **Random.**
- **Chaser:** navigates by grid shortest paths, using BFS distance tables precomputed per map on the GPU, toward the enemy's last-seen cell. It aims the turret and fires when aligned within 5° and in line of sight.
- **Sniper:** moves to cover with long sightlines, then holds, aims, and fires.
- **Kiter:** keeps about 6 m of range and circles while firing.

**Learned policy, "EntityGRU" (ours), ~0.5–1M parameters:**
1. Per-token encoders: an MLP for proprioception, a circular 1D conv for lidar, and MLPs for the enemy token and each shell.
2. One or two transformer self-attention layers over the tokens, with masks for absent entities.
3. Pooling, then LayerNorm.
4. A GRU(256), which provides the memory needed under fog of war.
5. Four categorical action heads.
6. An asymmetric critic: an MLP over the GRU state concatenated with the privileged state.

**Comparison architectures:** an MLP with a 4-frame stack (no memory), and an MLP+GRU (memory, but no attention or conv).

All models are built through a registry: `build_model(cfg.model.name, cfg)`.

## 8. Training

**Recurrent PPO from scratch:**
- GAE, clipped surrogate objective, value loss, annealed entropy bonus, advantage normalization;
- BPTT over 32-step chunks with stored hidden states, reset at episode ends;
- minibatch shuffling and several epochs with target-KL early stop;
- Adam with warmup and cosine LR decay, grad-norm clipping at 0.5, bf16 autocast.

**Opponents:** arenas are split into G groups (about 8). Each group faces one opponent: the current self or a frozen snapshot. Assignments are resampled each iteration, and each opponent's GRU state is tracked. Snapshots are added to the pool every K iterations, with reservoir sampling if the pool gets large.

**Self-play schemes** (the main experimental variable):
1. **Naive SP:** always the current self.
2. **FSP:** uniform over past snapshots, plus 20% current self (Heinrich et al., 2015).
3. **PFSP:** snapshots weighted by (1 − p_win)², using running win-rate estimates (Vinyals et al., Nature 2019).
4. **League (AlphaStar-style, scaled down)** with three learners:
   - a *main agent*: PFSP over the league plus 35% self-play;
   - a *main exploiter*: trains only against the current main agent, and resets when it wins more than 70% or its budget runs out;
   - a *league exploiter*: PFSP over the frozen league, with periodic resets.
   
   Environment share is 50/25/25. The league is compared to the other schemes **at equal total environment steps**.

**Logging:**
- TensorBoard + CSV: losses, entropy, KL, clip fraction, LR, steps per second, win/draw/loss per opponent class, episode length, shots and hits.
- Each run directory holds the resolved config, git hash, environment info, and `pip freeze`. Seeds are fixed.

## 9. Experiments

Each run gets a budget **B**, set after a throughput benchmark so that about 4 runs in parallel each finish within roughly an hour.

| Experiment | What varies | Base | Seeds | Purpose |
|---|---|---|---|---|
| Schemes | Self-play scheme: naive / FSP / PFSP / league | EntityGRU, shaped reward, all train maps | 3 | Headline result; ablation axis 1 |
| Architectures | Architecture: MLP-stack / MLP+GRU / EntityGRU | PFSP | 2 | Architecture comparison |
| Rewards | Reward: annealed shaping vs sparse | PFSP + EntityGRU | 2 | Ablation axis 2 |
| Critic ablation | Critic: asymmetric vs symmetric | PFSP + EntityGRU | 2 | Dropped for the learner and start-state study (§17) |
| Map-diversity ablation | Map diversity: 3 families vs blocks only | PFSP + EntityGRU | 2 | Dropped for the learner and start-state study (§17) |
| Hyperparameters | Hyperparameter sweep, ≥4 configs (LR × entropy) | PFSP + EntityGRU, 0.25B | 1 | Tuning on val |
| Exploiters | Exploiters: a fresh MLP+GRU PPO best response against each frozen final agent from the scheme comparison | — | 1 per target | Exploitability |
| Champion | Champion: best scheme trained longer | — | 1 | Web app and demo |

**Evaluation suite** (`src/carom/eval/`):
- **Tournament:** round robin among final agents, about 5 checkpoints per run, and the scripted bots. At least 512 games per pair on test-ID maps, sides balanced. Bradley–Terry Elo with bootstrap 95% CIs.
- **Exploitability:** the exploiter's final win rate against the frozen target on test maps. Lower means more robust.
- **Generalization:** win rate against the scripted bots on test-ID vs test-OOD maps, and under perturbed dynamics (3× lidar noise, ±30% speed, 2-step delay). This doubles as the edge-case analysis.
- **Metrics:** win/draw/loss, Elo, exploitability, shot accuracy, damage ratio, episode length, share of kills by ricochet.
- **Statistics:** mean ± 95% CI over seeds, and bootstrap over games.

## 10. Understanding and analysis

- **Error analysis:**
  - classify losses: shot from fog, ricochet or self-hit, stuck on geometry, timeout passivity, out-aimed;
  - counts per agent, death-location heatmaps, and replay GIFs of typical failures;
  - what the exploiters learned to do.
- **Linear probes on the GRU state:** decode the enemy's relative position, "enemy visible", and "shell incoming". The key plot is probe accuracy vs time since the enemy was last seen (a test of belief and memory), for EntityGRU vs MLP-stack.
- **Counterfactual interventions:**
  - mask the enemy token mid-episode;
  - reset the GRU state mid-episode;
  - mirror the observation (we expect mirrored actions).
  
  For each, measure the effect on actions and win rate.
- **Sparse autoencoder** on GRU states (8× overcomplete, L1 penalty): label features by correlation with game variables and show the situations that activate each feature most.
- **Iteration log** (`docs/iterations.md`): each real change driven by an evaluation result, as *observed → changed → measured effect*. At least two entries, and they must be genuine.
- **Throughput and latency:** environment steps per second vs number of arenas (GPU vs CPU), and policy latency in the web app.

## 11. Web app

FastAPI + uvicorn, with one WebSocket session per game.
- The server steps the single-arena environment (torch on CPU) and the agent at 15 Hz, and streams state to a vanilla JS canvas client with a flat, original look.
- **Features:**
  - pick an opponent: any agent from the tournament (all schemes), labeled by Elo tier, or a scripted bot (narrowed to a curated list in section 18);
  - human play: WASD to drive, the mouse aims the turret, click or Space to fire;
  - spectate agent vs agent;
  - overlays showing what the robot sees: lidar beams, fog, and the critic's win-probability bar.
- **Production features:**
  - per-IP rate limit and a cap on concurrent sessions;
  - structured JSON logs;
  - `/healthz` and `/metrics` endpoints (sessions, tick latency p50/p95);
  - an LRU cache of loaded models;
  - input validation and graceful disconnect handling.
- **Human-game log:** games are written to `data/human_games/*.jsonl` with outcome, opponent, map, duration, shots, and hits, and no personal data. A notebook evaluates them.
- **Running it:** locally with one command. A Dockerfile is optional (P2).
- **Human play-test plan:**
  - Who and when: the user plus a few friends on the user's laptop, Tue–Thu, aiming for at least 20 games, mostly against the champion.
  - Refreshing results: one command (`carom-report`) summarizes the games and rewrites the human-play table in `docs/evaluation.md` (§6), so late games don't need hand edits.
  - Fallback: if few or no games happen, the evaluation reports what exists (or drops the human line). No other claim depends on it.

## 12. Repository layout

```
README.md  SETUP.md  ATTRIBUTION.md  requirements.txt  pyproject.toml  uv.lock
configs/               Hydra configs (selfplay/, model/, reward/, maps/)
src/carom/
  env/                 arena physics, sensors, rewards, maps, Gymnasium wrapper
  models/              registry, entity_gru, mlp_stack, mlp_gru
  rl/                  ppo, rollout buffer, gae, selfplay schemes, league, snapshot pool
  agents/              scripted bots (random, chaser, sniper, kiter)
  eval/                tournament, bradley_terry, exploitability, metrics
  analysis/            probes, counterfactuals, sae, error taxonomy, replay rendering
  web/                 server, session, static/ (index.html, game.js, style.css)
  cli/                 train, evaluate, exploit, make_maps, export_models
data/                  maps/ (generated + script + checksums), human_games/
models/                final checkpoints (small), model card, load example
notebooks/             01_training, 02_selfplay_and_ablations, 03_tournament_elo,
                       04_architectures, 05_interpretability, 06_error_analysis, 07_human_games
videos/                demo + walkthrough (or links), gameplay clips
docs/                  design.md, iterations.md, figures/
```

Planning scratch files stay out of the graded repo (in a gitignored `plan/`), so the codebase stays clean. That includes `plan/attribution_log.md`, updated at every build step with what was generated, what was changed by hand, and what broke and how it was fixed. It is the source for ATTRIBUTION.md.

## 13. Rubric coverage map

**ML category: primary 15 claims.** This is a team project (confirmed 2026-11-29), so row 1 cannot be claimed. The other 14 rows total about 114 nominal points against the 73 cap, which leaves room for graders to reject several and still hit the cap. Sections 16–17 add candidates for the fifteenth slot (DQN from scratch, 10; the CSRL extension, 10).

| # | Rubric item (pts) | What satisfies it | Why it serves the research question | Planned evidence |
|---|---|---|---|---|
| 1 | Solo project (10) | Not claimable: team project | — | — |
| 2 | Developed policy-gradient method (10) | Recurrent PPO from scratch | The learner for every scheme | `src/carom/rl/ppo.py` |
| 3 | Multi-agent / self-play (10) | 4 schemes, including the league | The experimental variable | `rl/samplers.py`, `rl/league.py`, `rl/pool.py` |
| 4 | Exceptionally large dataset: >50K RL episodes (10) | Millions of episodes across runs | Robust policies need scale | Run logs (`runs/*/metrics.csv` -> `data/results/training_curves.json`); `notebooks/01` |
| 5 | Custom multi-paradigm architecture (10) | EntityGRU: attention + conv + GRU, asymmetric critic | Variable entities and fog of war | `models/entity_gru.py` |
| 6 | Functional web app (10) | Play against league agents | Humans as an out-of-distribution test | `src/carom/web/` |
| 7 | Production-grade deployment (10) | Rate limiting, monitoring, logs, error handling, caching | Reliable human-play data collection | `web/server.py`. Risk: a grader may see overlap with #6 |
| 8 | Custom environment and reward (7) | Tank-duel env, zero-sum annealed shaping | The testbed | `env/`; reward rationale in docs |
| 9 | Ablation study, ≥2 design choices (7) | The learner and start-state study (algorithm × reset distribution) and the reward comparison (plus the self-play scheme comparison) | Which choices drive robustness | `notebooks/01` (curves); `notebooks/08` (passes 2, 3, 7) |
| 10 | Simulation-based evaluation (7) | Tournament Elo + exploiter stress test | Measures robustness directly | `eval/`; `notebooks/08` (passes 1, 4–6) |
| 11 | Compared architectures (7) | The architecture comparison | Does memory or attention matter? | `notebooks/01` (curves); `notebooks/08` (pass 7) |
| 12 | Error analysis (7) | Failure taxonomy, heatmaps, replays | What the blind spots are | `analysis/errors.py`; `errors.json` (`docs/evaluation.md` §4) |
| 13 | Auxiliary interpretability model (7) | Sparse autoencoder on GRU states | What strategies were learned | `analysis/sae.py`; `sae_entity_gru.json` (`docs/evaluation.md` §4) |
| 14 | Behavioral / counterfactual / mechanistic analysis (7) | Probes + interventions | Does the agent track hidden enemies? | `analysis/probes.py`, `analysis/counterfactual.py`; `notebooks/08` (pass 7) |
| 15 | Edge cases / OOD analysis (5) | Maze maps + perturbed dynamics | Generalization axis | `generalization.json`, `perturbation.json` (`docs/evaluation.md` §1) |

**Secondary items** (implemented and documented; can be swapped in):
- iteration log (5) and hyperparameter tuning (5);
- Gymnasium API, learning curves, GPU training, LR scheduling, LayerNorm, grad clipping + bf16, baselines, modular code, minibatch shuffling, train/val/test split, ≥3 metrics, inference time, input normalization (3 each);
- design-decision write-up with evidence (GPU vs CPU env throughput) and a substantive ATTRIBUTION.md (3 each).

**Following Directions** (target: all):
- self-assessment;
- SETUP.md, ATTRIBUTION.md, and requirements.txt;
- all README sections, including Individual Contributions with each member's work;
- both videos (recorded by the user from our scripts and footage);
- the reflection (written by the user; we can draft prompts).

**Cohesion** (target: all):
- one research question in the README;
- the demo video's hook: an amateur human beat a superhuman Go AI by copying an exploit (Wang et al. 2023), so robustness matters;
- grounded in cited papers;
- the walkthrough follows the pipeline: env → PPO → league → evaluation → web;
- design choices justified in this doc and the README;
- metrics (exploitability, generalization) that measure the stated goal;
- every claim has a "why" column above;
- the codebase passes lint and type checks, with no stale files.

## 14. Priorities and schedule

- **P0, by Sun night:**
  - env, maps, and tests;
  - PPO and the 4 schemes;
  - the self-play scheme comparison running or done;
  - tournament + Elo, and exploiters launched;
  - a basic web app.
- **P1, Mon:**
  - the architecture and reward comparisons, the critic and map-diversity ablations, probes and counterfactuals, SAE, error analysis;
  - web production features;
  - notebooks and figures;
  - README, SETUP, ATTRIBUTION;
  - video scripts and footage, self-assessment draft.
- **P2, if time:**
  - more hyperparameter-sweep configs and the extended champion run;
  - Docker or public hosting;
  - a domain-randomization on/off ablation.
- **Tue–Thu:** the user records videos, runs the human play-test, and reviews. Fri: submit.

**Points safety.** The P0 items alone (env 7, PPO 10, self-play 10, dataset 10, EntityGRU 10, web app 10, simulation evaluation 7) total about 64 nominal points (the solo item does not apply to a team). P1 is the cushion against rejected claims.

**Cut order if behind:** drop these in order, so the cheapest losses go first:
1. extra hyperparameter-sweep configs;
2. the extended champion run;
3. SAE;
4. the critic ablation;
5. production web features;
6. the map-diversity ablation.

Never cut the self-play scheme comparison, the exploiters, the tournament, or the web app.

## 15. Left to the builder

- Exact constants after playtesting, network widths, PPO hyperparameter defaults.
- G, K, and the budget B after the throughput benchmark.
- File splits within the layout above, and how GRU chunks are stored.
- If the draw rate exceeds about 50% (passive standoffs), add a shrinking safe zone after 40 s and record it in the iteration log.

## 16. Addendum (2026-11-28 evening): LLM opponents, broadcast UI, free-for-all showcase

The user asked for frontier LLMs in the arena alongside the RL agents, in the style of the viral "AI tank battle" videos where tanks named after LLMs fight. The user's decisions:
- **Match format:** all measured results come from 1v1 duels. A free-for-all (FFA) showcase with 3–5 named tanks is for the demo only.
- **Claude:** Claude Sonnet 5.5 (`claude-sonnet-5-5`), using the user's own Anthropic credential.
- **Open model:** Qwen, run locally on the 4090 (open weights, no API key).

**How the research question widens.** LLM agents become one more class of *held-out opponent*: RL policies never train against them. The comparison also answers a design question: a slow, expensive, general reasoner versus a fast, cheap, specialized learned policy for real-time robot control.

**LLM agents write code** (the user's choice, following the reference video).
- **Same prompt for every model:** each LLM receives one task prompt describing the rules, coordinates, the observation dict, and the action dict, and writes a Python controller class.
- **Refinement loop** (an agentic code-as-policy loop, in the spirit of Code as Policies, Liang et al. 2023, and Eureka, Ma et al. 2024), about 4 rounds:
  1. write the controller;
  2. validate it and run a smoke test (crashes go back to the model as errors);
  3. play matches against the scripted bots on validation maps;
  4. return a compact report (win/draw/loss per opponent, failure-taxonomy counts, notable events) and ask for an improved version.
  
  The best round on validation becomes the agent.
- **Sandbox:** generated code runs in a separate worker process with:
  - an AST whitelist (no imports beyond `math` and `random`, no dunder access, no `open`/`exec`/`eval`);
  - restricted builtins and memory/CPU limits;
  - a per-step timeout. A misbehaving controller is replaced by a no-op and reported.
- **Prompt engineering:** three designs, compared by the win rate of their generated controllers:
  - **P1:** minimal spec;
  - **P2:** spec plus tactics hints and "plan before coding" (chain of thought);
  - **P3:** spec plus a few-shot example controller.
- **Backends:**
  - Claude Sonnet 5.5 through the Anthropic SDK (streaming, a cached system prompt, refusal handling, the server-side fallback the API guide recommends);
  - Qwen2.5-Coder-7B-Instruct with local transformers on the 4090;
  - a mock backend for tests.
- **Generated controllers in the system:** they become ordinary entries in tournaments, the web app, and the showcase, so they are compared with RL on identical maps and seeds.

**Three RL reward designs** (the user's request; also a three-way reward ablation):
- **Binary:** ±1 for win/loss only.
- **Sparse:** win/loss plus ±0.2 hit events, annealed. This is the default.
- **Dense:** sparse plus zero-sum *potential-based* per-step shaping: aim at a visible enemy, stay inside the zone (Ng et al., 1999), so the optimal policy is preserved.

The showcase lineup is RL·Binary, RL·Sparse, RL·Dense, Claude, and Qwen.

**UI** (the user's choice): the white broadcast style of the reference screenshot, improved:
- white arena, maze walls drawn as thin charcoal lines over a faint gray band showing their true physical width (shells visibly bounce there);
- colored tanks with name labels;
- small dark shells;
- a "time left" card;
- a bottom scoreboard with tank icons and kill counts.

**FFA showcase.** A separate single-arena module (`env/ffa.py`) that reuses the duel physics primitives, so duel behavior and the running experiments are untouched.
- RL agents receive the duel-format observation built around the *nearest visible* enemy.
- Lidar sees every tank.
- Last tank standing wins.

**Making the RL agents as strong as possible.** The research runs (the scheme, architecture and reward comparisons, and the critic and map-diversity ablations) stay as designed. The deployment champion (the champion run) gets:
- the best scheme from the scheme comparison;
- a longer budget;
- a small share of scripted-bot opponents in its pool. The scripted bots mirror the LLM agents' executor, so the champion learns to punish planner-style play.

The champion is labeled as a deployment model, and is not used in the held-out-opponent comparisons.

**New rubric hooks:**
- API integration with a frontier model (5);
- prompt engineering over three designs (3);
- few-shot / chain-of-thought (5);
- local transformer LM inference (3);
- real-time inference with latency constraints (7);
- design-decision evidence: LLM vs RL latency and cost (3).

## 17. Addendum (2026-11-28 night): deathmatch, CSRL resets, on-policy vs off-policy

**Why.** Supervising the live game and 64-duel head-to-heads (`plan/notes.md`) showed:
- our best PPO policy only ties Claude's code (26–1–37 and 30–1–33);
- the failure taxonomy says why: 54–59% of RL losses to Claude are `out_aimed`, i.e. it loses shootouts;
- in the free-for-all, rounds stall once only RL tanks remain.

The user approved three changes, and dropping the critic and map-diversity ablations to pay for them in GPU time.

**1. Deathmatch showcase** (replaces last-tank-standing):
- a 3:00 match clock;
- a dead tank respawns after 5 s at a random free cell at least 4 m from every living tank;
- kills, deaths and K/D on the scoreboard, plus a kill feed;
- a self-hit death counts as a death with no kill credit;
- no safe zone; the kill count is the objective, which removes the stall;
- RL controllers get a fresh memory at respawn.

**2. The learner and start-state study: a controlled 2×2.** Factors: {on-policy PPO, off-policy DQN} × {standard spawns, CSRL resets}. Fixed for every arm:
- reward: binary (win/loss only), the sparse-reward setting CSRL targets;
- network body: the feedforward frame-stack MLP (`mlp_stack`), so the off-policy learner needs no recurrent replay;
- opponents: a fixed pool of scripted bots plus the frozen seed-0 self-play policies from the scheme comparison, which removes self-play non-stationarity as a confound;
- budget: 150M agent-steps;
- seeds: 3.

Evaluation:
- learning curves against the bots on validation maps;
- final win rate on held-out maps against held-out opponents (the seed-1 self-play policies and Claude's best program);
- the share of `out_aimed` losses.

Hypotheses:
- H1: CSRL resets speed up learning under the binary reward;
- H2: the gain is larger for the off-policy learner (the paper only tested TD7/TD3);
- H3: CSRL lowers the share of `out_aimed` losses.

**CSRL adaptation.** Source: Toussaint, Braun, Jordana, Auddy, Cobo-Briesewitz, Shcherba, Burghoff & Carpentier, *Combining Constrained Sampling and Reinforcement Learning for Manipulation*, CoRL 2026; code `LIS-TU-Berlin/csrl`, `CSRL_resetter.py`.

| Paper | Ours |
|---|---|
| Constrained sampling: physically feasible configurations (contacts, statics) from an Augmented-Lagrangian solver | Vectorized rejection sampler: both tanks in free space, separation ≥ 1.5 m |
| Goal configuration *g* | A "firing solution": clear line of sight, range ≤ 6 m, learner's turret projected onto the aim constraint (±10°) |
| Start *s′* | The standard fair spawn |
| Projected interpolation (Eq. 9): nearest sample in *D* to *t·φ(s′) + (1−t)·φ(g)* | Same rule. *D* = 64 constraint samples per reset plus *g* and *s′*; *φ* = normalized positions plus weighted aim error (*w* = 0.5) |
| *t* ~ U(0, α), α = min(1, (step + T_block)/T_curr), linear | Same; T_curr = 50% of budget, T_block = 2% |
| Learner: TD7 (+HER), off-policy only | PPO **and** DQN (the extension) |

Deviation: the paper also scales the episode time limit with α; we keep the game's limit fixed, because near-goal starts end quickly anyway.

**DQN, from scratch.** Design:
- dueling Q-head over the 54 joint actions, on the same frame-stack body;
- Double-DQN targets with 5-step returns, a Huber loss, and a hard target-network copy;
- a GPU replay ring that stores single frames and rebuilds the frame stacks and n-step returns at sample time (4× less memory than storing stacks);
- Ape-X ε ladder across arenas, ε_i = 0.4^(1+7i/(N−1));
- replay ratio about 4 samples per transition.

Evaluation, the web app and export reuse the policy interface: `act()` is greedy in Q.

**3. Deathmatch lineup:** PPO champion (from the champion run), DQN (the best DQN arm of the learner and start-state study), PPO+CSRL (the study's best PPO+CSRL arm), Claude, Qwen, and the BFS Planner. The reward-design tanks stay in the picker.

**New rubric hooks:**
- DQN with replay and target networks (10);
- "significant methodological extension": CSRL from single-agent manipulation to competitive multi-agent play, and to on-policy learning (10);
- the 2×2 replaces the critic and map-diversity ablations as the two-factor ablation (7).

**Addendum to §17 (2026-11-28, 23:30): dodge drills.** The user asked why RL tanks don't dodge. Three causes:
- **Physics.** Shells fly at 6 m/s; tanks reach 2 m/s forward and 1 m/s in reverse, and can only move along their hull. A dodge is possible only from about 4.5 m, and only for a tank already side-on to the shell's path.
- **Practice.** Fair spawns are far apart, so dodgeable situations are rare in training.
- **Credit.** A hit costs 1 of 3 HP. Under the win/loss reward its cost arrives only at the end of the episode.

A raw hit penalty was rejected: it changes the objective and rewards hiding. Instead, CSRL goals can now be *incoming-fire drills* (`csrl.p_defense`):
- the enemy has just fired from 4.5–7.5 m on a collision course;
- the learner's hull is projected 45–135° off the shell's path, so the dodge is feasible;
- the arena injects the in-flight shell.

The value function learns that HP matters, so dodging gets credit through bootstrapping.

`csrl.until_frac` returns the champions to fair spawns for the final 20% of training.

**Dodge test** (`carom-eval dodge`): 512 standard drills per agent. A tank that does nothing is hit in 100% of them.

| Agent | Dodged, before drills (256 drills each) |
|---|---|
| Claude·v4 | 96% |
| Claude | 77% |
| RL·Naive | 54% |
| RL·FSP | 42% |
| Kiter | 34% |
| Planner | 22% |

**Runs:**
- the champion runs: PFSP self-play, 1B steps, CSRL with 50% drills;
- the drill arm: a controlled PPO+CSRL+drills arm, 3 seeds, compared against the PPO+CSRL arm of the learner and start-state study.

Hypothesis H4: drills raise the dodge rate without lowering Elo.

## 18. Addendum (2026-11-29, 00:00-02:00): the six-tank showcase under Arena rules

**What the user asked for.** Six tanks:
1. an LLM tank done properly, as in the reference video;
2. three RL tanks with sparse, dense and binary rewards, each trained long enough;
3. one RL tank with better reset sampling (CSRL + OmniReset) on the best reward;
4. "Dodger", trained by imitation with an MSE loss.

Plus volleys of 1–5 shells (a full volley reloads in 3 s), bullets with up to 5 bounces, a fix for camping ("stuck reward hacking"), and two explainers for a non-RL audience.

**What the reference video does** (a 50-round free-for-all between programs written by ChatGPT, Claude, Gemini, DeepSeek and Doubao):
- Each program gets the full state: every tank, every bullet with its velocity, and the walls as rectangles.
- Bullets ricochet many times; 50 of the winning Claude program's 96 kills were ricochets.
- The winners plan (navigation and aim) and then rehearse 9–23 candidate moves for 1.2–1.5 s against the predicted bullet paths before acting.

Our first harness gave the LLMs fog of war, 1-bounce shells and a 2 ms budget, which ruled that design out.

**Arena rules** (`arena_config()`), used for the showcase and every app match; research runs keep the classic rules:
- volleys (`fire` = 0–5 shells in a 6° fan; reload 0.5 s plus 0.625 s per extra shell);
- shells bounce up to 5 times and live 5 s (fired in random directions on the validation mazes, 71% of 4,000 shells use all 5 bounces before expiring);
- 10 shell slots;
- full information;
- the ballistic sight in every RL tank's observation (below).

The fire head is sized from the rule set, and a network plays under the rules it was trained for. Bots, LLM programs and human players fit either rule set, so the app uses Arena rules unless a classic-trained research network plays (its observation size needs the classic rules); under Arena rules the fog overlay in play mode is off. Ricochets and full information make hiding behind walls unsafe, which addresses the camping seen in the 1-bounce deathmatch.

**Bank shots** (the user: every tank should use walls and geometry to hit targets):
- **Ballistic sight** (`env/ballistics.py`): for 13 turret offsets (0, ±4, ±8, ±12, ±20, ±35, ±60°), two flags: would a shell fired there now hit the enemy within 2 s, directly or off walls, and would it come back at the shooter. Virtual shells use the game's own shell physics; they agree with real shells on 200 of 200 random states. Cost: about 14% slower GPU steps.
- **Why a feature:** a 5-bounce path is too long a chain for the policy to infer from wall pixels within our budgets; the sight turns "where does this angle go" into one observation, and the policy still decides when to fire and where to move.
- **Bank drills** for RL·Omni: a sixth start region (below).
- The LLM tank gets the exact physics in its spec and searches bank shots in its own code; Dodger sees the sight while it imitates that program.

**RL tanks** (the Arena v1 training: PFSP self-play PPO, 4096 arenas × 64 steps = 262,144 samples per update):
- Budgets follow the sample needs reported in SediBY571's AlphaNIST reproduction (dense about 0.3B, sparse 1–1.6B, binary still improving at 5B frames), scaled to fit one shared 4090 by the deadline: binary 1.5B, sparse 1B, dense 0.6B.
- A run whose learning curve is still climbing at the end extends itself by +50%, up to 2× (`rl/extend.py`).
- We chose PPO over off-policy learning because our DQN cannot do self-play; the learner and start-state study measures the on- versus off-policy difference.

**RL·Omni** (run `E10_omni`):
- **Reward:** dense, the best baseline at 250M steps (0.85 vs 0.79 sparse and 0.61 binary against the bots).
- **Starts:** an OmniReset bank (Yin et al., ICLR 2026) with six regions:
  - spawn, a fixed 25% (the real start);
  - contact;
  - aim;
  - near-kill (enemy on 1 HP with our shell in flight, about half land);
  - dodge;
  - bank shot (enemy hidden behind walls at 3–10 m, our turret on an angle the sight says ricochets into it; about half of random hidden pairs have one).
- The ricochet search traces shells for 2 s. On the GPU it costs about 50 ms per call whether it searches 2 maps or 500, so it fills a pool from 512 random training maps at a time, and an arena that draws a bank drill moves to that drill's map.
- CSRL's constrained sampler fills the regions with feasible states.
- Success-guided sampling (EMA window 100, weights peaking at a 0.5 success rate, temperature 2, a floor) replaces the hand-made α schedule.
- **Fan drills** (a fine-tune added 2026-11-29 evening):
  - The single-shell dodge drills never show the volleys every tank meets in the showcase.
  - We fired the same 256 Arena drills as fans. RL·Omni (iteration 382) escaped 9% of 3-shell fans and 9% of 5-shell fans, against 84–86% of single shells.
  - Claude's program escaped 98.8% / 72% / 40% (1 / 3 / 5 shells). The best a constant drive/turn move can do is 99.6% / 70% / 32%.
  - **The fan fine-tune** (run `E10_omni_fan`) warm-starts from the final policy and opponent pool of `E10_omni` (`init.run`). It trains 200M more steps with a seventh region, `fan`: the dodge drill fired as a 2–5 shell volley, fanned exactly as a real volley leaves the barrel. It uses lr 1e-4 and entropy 0.001, where `E10_omni` ended.
  - **The control** (run `E10_omni_more`): the same warm start and budget, without fans.
  - The showcase seat goes to whichever of `E10_omni` and `E10_omni_fan` has the higher Arena Elo.
  - The dodge test also runs with 3- and 5-shell volleys (`--volley`).

**Dodger** (the imitation experiment, `carom-imitate`):
- **Student and teacher:** a recurrent policy cloned from Claude's best Arena program. The teacher labels every step in shadow mode.
- **DAgger:** in round r the teacher drives a 0.5^r share of the episodes and the student the rest (round 0 is plain behaviour cloning); the teacher labels every step and the dataset grows each round.
- **Loss:** MSE (Brier score) on action probabilities, the user's choice; cross-entropy is the comparison.

**LLM tank:**
- Spec: the exact shell physics (substeps, the reflection rule, 5 bounces), volleys and full information.
- Budget: 10 ms instead of 2 ms.
- Prompt: `p4_simulate` describes the video's plan → rehearse → act design.
- Process: 6 refinement rounds against the bots, under Arena rules.

**Explainers:**
- **Generations:** one RL tank at 0/20/40/60/80/100% of training in a single deathmatch.
- **Live column** (`static/live.js`; the user, 2026-11-29: keep the game UI clean and move the logic to a right-hand column):
  - The arena shows only walls, shells, tanks, names and HP. A dashed ring marks the followed tank.
  - The right-hand column follows one tank: click a chip, the tank, or its card, or choose Auto, which follows the tank in the most danger.
  - **Lens:** a zoomed live view of that tank with its 9 rehearsed moves and the shells' flight paths.
  - **SEES:** shells within 6 m, the nearest enemy's distance, and whether it is in sight.
  - **THINKS:** for a network, each head's action probabilities with the sampled one outlined, the critic's win %, and its decision time. For a program, its decision time. For both, the rehearsal as a 3×3 board of drive × turn.
  - **PRESSES:** the keys it pressed.
  - **Log:** a running log of volleys of 3+ shells, hits, kills, and close calls (at most 1 safe move), each resolved 1.5 s later as dodged, escaped anyway, or hit.
  - Every frame now carries each tank's keys and `brain` (who decides, decision time, per-head probabilities).
- **Dodge rehearsal** (the video's signature shot; `env/rehearsal.py`, `static/rehearsal.js`):
  - For every tank under fire, the server rolls out the 9 constant drive/turn moves it could hold for 1.5 s; the live column's lens draws them. Green means no shell hits it, red means it is hit, with a cross where the shell lands.
  - It also shows the keys the tank pressed, and a ring giving the outcome of its chosen move.
  - The moves are rolled out with the arena's own physics against the shells already in flight. Other tanks are left out and nobody fires again.
  - Shell flight does not depend on the move, so shells are traced once per tick and every move is tested against that trace.
  - Cost in a six-tank deathmatch on one CPU thread: 15 ms per tick at the median, 25 ms at p95. It is computed only while a viewer has the overlay on.
  - With scripted bots, 54% of ticks had a tank under fire; in 36% of those cases no constant move escaped. That is why switching moves mid-dodge pays.
- **Smooth motion** (`static/motion.js`):
  - The server sends 15 frames a second; the canvas draws 60 by running 1.5 frames behind (1.15 frames while you play). Tanks are interpolated between frames.
  - Shells replay their flight between frames under the wall rule; frames now carry shell ids and ages for this.
  - Deaths and respawns appear when their frame is shown. In play mode, key presses are sent at once instead of at the next 15 Hz tick.

**The app's tank list** (the user's choice, 2026-11-29):
- Up front: the showcase six and three bots (Planner, Kiter, Sniper).
- In a collapsed "Research · classic rules" group, labeled by Elo tier: one agent per training scheme. That is the best seed of each scheme in the self-play scheme comparison (PFSP, FSP, naive, league), the best champion run, the best seed of each arm of the learner and start-state study, and the best classic program per LLM.
- Extra seeds, ablations (the architecture, reward, map-diversity and hyperparameter runs, and Dodger·CE) and controls (`E10_omni_more`, the lower-rated Omni variant) stay out of the app. The generation snapshots appear only through the Generations preset.
- Classic and Arena agents cannot share a match, so the picker drops the clashing picks and says why.

**Evaluation:**
- Classic and Arena tournaments run separately, because their observations differ.
- A dodge test runs under each rule set.
- The Arena deathmatch K/D table uses the six-tank lineup and counts ricochet kills (kills by a shell that bounced off a wall; the video's winner made 50 of its 96 kills this way). The kill feed marks them with ↯.
