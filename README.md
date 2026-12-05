# Carom

**Exploitability of self-play controllers in a GPU-batched tank arena.** Henry Bao and Yu-Hsiang (Vito) Wang, Duke ECE 386 / CS 372, fall 2026.

Self-play reinforcement learning (RL) trains strong real-time controllers for competitive tasks, but win rate and Elo do not reveal whether a controller has weaknesses that a targeted adversary can exploit. Adversarial policies have defeated self-play agents in simulated robotics and in Go (Gleave et al., 2020; Wang et al., 2023). Which training choices reduce this exploitability remains open, because the comparison needs many controlled training runs and a dedicated adversary for every resulting policy. Carom measures exploitability directly. It trains a best-response exploiter against each of the 12 self-play policies that four opponent-sampling schemes produce, then repeats the attack with stronger exploiters, and it measures the effect of the network architecture, reward function, start-state distribution and learning algorithm in controlled ablations. The key implementation is a PyTorch-vectorized tank-combat simulator that steps 8,192 arenas in parallel on one GPU (0.94 million environment steps per second, or 0.68 million with the policy in the loop), which makes dozens of from-scratch recurrent PPO runs and a dedicated exploiter per policy affordable. Against the baseline exploiter, prioritized fictitious self-play (PFSP) had the lowest exploiter win rate (2–4% across seeds, overlapping naive self-play's 2–7%) and an AlphaStar-style league the highest (8–22%), although Elo could not separate the schemes. Exploiters initialised from the victim's own weights defeated all 12 self-play policies (exploiter scores of 0.53–0.80, where a draw counts half), the separation between schemes disappeared, and adversarial fine-tuning did no better than a matched control. Carom also compares the learned policies with planning-based controllers, which choose actions by simulating their consequences. A controller program written by Claude ranked first in Elo, within the confidence interval of the best RL policies, and evaded fire best at every volley size. System 0, a GPU-batched runtime shield that simulates 49 candidate maneuvers with the simulator's own physics, escaped every volley that any maneuver could escape, but policies trained under it came to depend on it. These results suggest that robustness claims for self-play controllers need escalating adversaries, and that a shield which closes one failure mode must stay in place at deployment.

## What it Does

Carom is a top-down tank-combat arena with its own physics, written in PyTorch so that thousands of arenas advance in one call on a GPU. Differential-drive tanks carry a lidar and an independent turret, choose a drive, turn, turret and fire action at 15 Hz, and fire shells that ricochet off the walls of procedurally generated 16 × 16 m maps. The repository trains these tanks with self-play RL, trains an exploiter against each self-play policy, and evaluates every policy on held-out maps, under perturbed dynamics, against scripted bots and against controller programs written by large language models (LLMs). It also adds System 0, a runtime shield that runs under a trained policy, and serves the trained policies in a browser app. In the app you can play against any policy, watch two controllers duel, or watch a seven-tank match while a side panel shows what one tank observes, the action probabilities of its policy network, and which keys it pressed.

![The Carom web app during a seven-tank Arena v2 match: the maze with shells in flight, the scoreboard, and the Live column for the followed tank](docs/figures/app_showcase.jpg)

*A seven-tank match in the app. The Live column follows one tank: what it observes, the probability its policy network gives each choice on the four action heads, and which of the nine drive-and-turn moves, held for 1.5 s, would avoid every shell in the air.*

## Key contributions

Prior work demonstrated adversarial policies against individual self-play agents (Gleave et al., 2020; Wang et al., 2023). Carom compares exploitability across opponent-sampling schemes under controlled conditions, shows that the comparison changes with the exploiter's strength, and measures what a planning-based runtime shield adds to a learned policy and what it costs.

1. **Exploitability measured separately from strength.** Each of the 12 self-play policies has a tournament Elo, a bot score and the scores of three exploiters of increasing strength. The separation between schemes that the weakest exploiter finds disappears against the strongest ([§1](docs/evaluation.md#1-which-self-play-scheme-is-hardest-to-exploit), [§8](docs/evaluation.md#8-stress-test-stronger-attackers-then-a-patch)).
2. **Controlled, seed-level ablations of one training pipeline.** Opponent sampling, network architecture, learning algorithm, start-state distribution, reward function and imitation are varied on the same simulator, and seven headline claims are checked seed by seed ([§2](docs/evaluation.md#2-ablations-what-else-changes-robustness), [pass 10](docs/results_analysis.md#pass-10-which-claims-survive-a-seed-level-audit)).
3. **A GPU-batched runtime shield, and evidence that policies come to depend on it.** System 0 escapes every escapable five-shell volley (193 of 193). Policies trained under it escape only 29–41% of five-shell volleys without it, against 57% and 75% for the policies they started from ([§3b](docs/evaluation.md#3b-arena-v2-seven-tank-brawls-with-power-ups)).

## Quick Start

```bash
git clone https://github.com/Yu-HsiangWang/Carom.git carom && cd carom
./carom.sh setup         # Python 3.12 environment from uv.lock (needs uv)
./carom.sh play          # then open http://localhost:8000
```

No GPU is needed, because the trained policies ship in `models/`. `./carom.sh help` lists the other everyday commands: re-run the notebooks, check the code (ruff, mypy and a code clarity report) and delete caches. The app has three modes:

- **Showcase:** 3-minute matches for up to seven tanks on Arena v2 mazes with power-ups, respawns, a kill feed and a scoreboard. Its preset, **The lineup**, puts Claude's two programs against two policies trained under System 0 (Omni + Dodge + Aim and Sparse + Dodge + Aim) and three policies from the Arena v2 training (Omni, Sparse and Binary, named after their training recipes).
- **Watch:** a duel between any two controllers.
- **Play:** you against a controller. W/S drive, A/D turn, the mouse aims the turret, and a click or Space fires.

Every mode can also run on a map you draw (**Map → Draw a map**). Before a match, the server checks the map's size for the rule set, a solid border, one connected floor and, for duels with mirrored spawns, 180-degree symmetry. No policy trained on a drawn map, so each one is an out-of-distribution test. [SETUP.md](SETUP.md) covers training, evaluation and the remote-GPU workflow.

## Video Links

- **Demo** (4:09, for a non-specialist audience, no code): [videos/demo.mp4](videos/demo.mp4).
- **Technical walkthrough** (9:48: code structure, the ML techniques, the key contributions): [videos/walkthrough.mp4](videos/walkthrough.mp4).

## Evaluation

Every reported number comes from held-out test maps: 2,500 maps from the training families (blocks, rooms and pillars) and 2,500 mazes that no research run saw. Validation maps were used only for tuning, apart from the Arena v2 lineups in [§3b](docs/evaluation.md#3b-arena-v2-seven-tank-brawls-with-power-ups). Elo is a Bradley–Terry fit with bootstrap 95% confidence intervals, anchored so that the random bot is 0. Policies are evaluated under three rule sets, each on its own because the observations differ:

- **Classic rules** (the self-play policies and every ablation): single shells with one ricochet, and fog of war.
- **Arena rules v1** (the six-tank lineup, including Claude's program and its imitation): volleys of up to five shells, five ricochets and full information.
- **Arena v2** (seven-tank matches, System 0 and the web app): the v1 volleys, with power-ups and respawns.

| Question | Result | Section |
|---|---|---|
| Which opponent-sampling scheme is hardest to exploit? | PFSP had the lowest exploiter win rate (2–4% across seeds, overlapping naive self-play's 2–7%), and the league, the most elaborate scheme, the highest (8–22%). Elo could not separate the schemes. | [§1](docs/evaluation.md#1-which-self-play-scheme-is-hardest-to-exploit) |
| Does the ranking survive stronger exploiters? | No. Exploiters initialised from the victim's own weights beat all 12 self-play policies (exploiter scores of 0.53–0.80, where a draw counts half, at the baseline exploiter's 75M-step budget), and the schemes' ranges overlap. Adversarial fine-tuning against these exploiters did no better than a matched control fine-tune. | [§8](docs/evaluation.md#8-stress-test-stronger-attackers-then-a-patch) |
| Which other training choices change strength? | Architecture: every EntityGRU seed rates above every MLP seed, with or without a GRU. Start states: CSRL resets add 155 Elo for PPO and nothing for DQN. Reward: dense, the best at 250M steps, rated lowest at full budget, and its bot score was already last at a matched 600M steps. | [§2](docs/evaluation.md#2-ablations-what-else-changes-robustness) |
| How do learned policies compare with an LLM-written controller? (Arena rules v1) | Claude's program has the highest Elo (its confidence interval overlaps the best RL policies'), the best K/D (1.29) and the best dodge rate at every volley size. Imitating it with behaviour cloning and DAgger recovered little of that. | [§3](docs/evaluation.md#3-the-six-tank-lineup-under-arena-rules-v1) |
| Can an LLM write the controller? | Claude's Arena program scored 0.964 against the scripted bots after 6 rounds of refinement, for $0.94, plus $0.64 for a first attempt cut off at the output limit. Qwen2.5-Coder-7B never wrote a program that landed a shot. | [§5](docs/evaluation.md#5-llm-written-controllers) |
| What does a death cost change in seven-tank matches? (Arena v2) | It taught the RL policies to stay alive (2–3 times fewer deaths), and three of the four also killed less. | [§3b](docs/evaluation.md#3b-arena-v2-seven-tank-brawls-with-power-ups) |
| Does a runtime shield help? (System 0) | With System 0, every policy from the System 0 training escapes every escapable volley. In each of the three play settings (no shield, dodging on every tank, dodging and aiming on every tank), the best of these policies outscores stage-1 Omni from the Arena v2 training: 10.6, 8.9 and 9.6 points per match against 8.9, 3.7 and 4.8. | [§3b](docs/evaluation.md#3b-arena-v2-seven-tank-brawls-with-power-ups) |

![Bot score during training for each reward, under classic rules at equal budget and under Arena rules v1 at full budget](docs/figures/train_rewards.png)

*Bot score during training, by reward function. Left: classic rules at equal budget, mean over seeds with the seed range shaded; dense leads on average. Right: Arena rules v1 at full budget, one run per reward; all four pass 0.87. From `notebooks/01_training_curves.ipynb`.*

![The strongest attack found against each of the 12 self-play policies, for three kinds of exploiter](docs/figures/stress_test_attacks.png)

*The strongest exploiter score found against each of the 12 self-play policies, for three exploiters: the baseline fresh exploiter (75M steps), a fresh exploiter with the victim's own 250M-step budget, and a victim-initialised exploiter (75M steps). From `notebooks/07_stress_test.ipynb`.*

[docs/evaluation.md](docs/evaluation.md) holds the full tables, the source file in `data/results/` behind each one, and the caveats. [docs/results_analysis.md](docs/results_analysis.md) re-analyses the results in ten passes and states which claims hold for every seed. Every figure is drawn by a notebook from `data/results/` alone.

## Individual Contributions

The work split into two tracks that ran in parallel. Henry built the training side, which produces the policies. Vito built the robustness and deployment side, which attacks, analyses and serves them. Both of us worked on the shared parts in the last row.

| Member | Contributions |
|---|---|
| Henry Bao | **Training: simulator, learners and ablations.** The GPU-batched tank simulator and its procedural maps (`src/carom/env/`). The recurrent PPO and DQN learners (`src/carom/rl/`) and the network architectures (`src/carom/models/`). The four opponent-sampling schemes and the exploiter test ([§1](docs/evaluation.md#1-which-self-play-scheme-is-hardest-to-exploit)). The ablations of architecture, reward, learner and start states ([§2](docs/evaluation.md#2-ablations-what-else-changes-robustness)). The six-tank lineup under Arena rules v1, with behaviour cloning and DAgger ([§3](docs/evaluation.md#3-the-six-tank-lineup-under-arena-rules-v1)). Training the Arena v2 policies ([§3b](docs/evaluation.md#3b-arena-v2-seven-tank-brawls-with-power-ups)). The demo video. |
| Yu-Hsiang (Vito) Wang | **Robustness, analysis and deployment.** The stress test, with stronger attackers, an adversarial fine-tune against a matched control and a re-attack ([§8](docs/evaluation.md#8-stress-test-stronger-attackers-then-a-patch), [docs/stress_test.md](docs/stress_test.md), `notebooks/07`). The adversarial-map search ([§9](docs/evaluation.md#9-adversarial-maps), [docs/adversarial_maps.md](docs/adversarial_maps.md), `notebooks/09`). The System 0 runtime shield ([§3b](docs/evaluation.md#3b-arena-v2-seven-tank-brawls-with-power-ups)). The analysis of what the policies learned: probes, counterfactuals, a sparse autoencoder and the failure taxonomy ([§4](docs/evaluation.md#4-what-the-policies-learned)). The LLM-written controllers ([§5](docs/evaluation.md#5-llm-written-controllers)). The web app and its map editor (`src/carom/web/`). The technical walkthrough video. |
| Both | The research question and the design decisions ([docs/design.md](docs/design.md)). Running the experiments on the shared lab GPU through the job queue (`carom-queue`). Reading the results and deciding the next iteration ([docs/iterations.md](docs/iterations.md)). The seed-level results analysis ([docs/results_analysis.md](docs/results_analysis.md)) and the documentation. |

How AI tools were used, and what was generated, changed by hand and debugged, is in [ATTRIBUTION.md](ATTRIBUTION.md).

## Research context

> *Which training choices make a learned real-time controller hard to exploit, and how do learned controllers compare with planning-based controllers, such as a program written by an LLM?*

Self-play agents can rate highly and still fail against a targeted adversary. Gleave et al. (ICLR 2020) trained adversarial policies that defeated the self-play agents of Bansal et al. (ICLR 2018) through unnatural behaviour, and Wang et al. (ICML 2023) defeated the superhuman Go program KataGo in the same way, after which an amateur human reproduced the exploit by hand. A self-play controller should therefore be judged by how hard it is to exploit, not only by how often it wins. Prior work attacks individual agents. Carom asks which training choices change exploitability, so it varies the following axes, each taken from the literature, under controlled conditions:

- **Opponent sampling:** fictitious self-play (Heinrich et al., 2015), its game-theoretic generalization (Lanctot et al., 2017) and AlphaStar's prioritized league (Vinyals et al., 2019).
- **Start-state distribution:** CSRL constrained resets (Toussaint et al., CoRL 2026) and OmniReset (Yin et al., ICLR 2026).
- **Reward design:** potential-based shaping, which leaves the optimal policy unchanged (Ng et al., 1999).

The learners are PPO (Schulman et al., 2017) with an asymmetric critic (Pinto et al., 2018) and DQN (Mnih et al., 2015). The LLM-written controllers follow Code as Policies (Liang et al., 2023) and Eureka (Ma et al., 2024), and System 0 follows runtime shielding (Alshiekh et al., 2018). The full reading list is in [ATTRIBUTION.md](ATTRIBUTION.md), and the terms used here are defined in the [terminology table](docs/results_analysis.md#terminology).

## Method

Each component is specified, with its settings and source files, in [docs/methods.md](docs/methods.md).

- **Simulator.** One call advances every arena: physics at 30 Hz, control at 15 Hz, episodes of at most 900 decisions. The web app runs the same environment code on CPU.
- **Policy network (EntityGRU).** Each entity becomes a token: an MLP encodes the tank's own state, a circular 1D convolution encodes the lidar, and MLPs encode the opponent and each shell. Masked self-attention layers combine the tokens, a GRU carries memory across steps under fog of war, and the critic also observes the hidden opponent during training.
- **On-policy RL (every RL policy except the DQN runs).** Recurrent PPO written from scratch: each iteration collects a 64-step rollout from 8,192 arenas and updates on it with GAE (γ = 0.995, λ = 0.95) and a clipped surrogate objective (ε = 0.2).
- **Off-policy RL (the learner and start-state study only).** A dueling double DQN over the 54 joint actions, learning from a replay buffer of about 2.1M transitions with 5-step returns and an Ape-X ε ladder.
- **Imitation.** Behaviour cloning on an LLM-written teacher program, followed by DAgger rounds in which the student drives with probability 1 − 0.5^r.
- **Training distribution.** Opponents (naive self-play, FSP, PFSP or a league; a fixed pool in the learner and start-state study), start states (fair spawns, CSRL resets or OmniReset drills), a random training map per episode, and ±15% dynamics randomization.
- **Rewards.** Zero-sum duels (binary; shaped, which adds annealed hit events and which the tables call "sparse"; and dense, which adds a potential-based aim and zone term) and non-zero-sum seven-tank matches (kills, self-kills and a death cost).
- **Exploiters.** A PPO policy trained against one frozen victim; the stress test adds a fresh exploiter with the victim's full budget and a victim-initialised exploiter.
- **Planning-based controllers.** LLM-written programs, refined over rounds against the scripted bots inside a sandbox, and System 0, which simulates 49 two-phase maneuvers 1.47 s ahead with the simulator's own physics and replaces the policy's movement keys only when they lead into a hit.

## Design decisions

- **The simulator runs on the GPU.** At 8,192 arenas it reached 937,933 environment steps per second, and 684,836 with the policy in the loop, against 15,746 with the policy on the best CPU setting (`data/results/throughput.json`, measured during development). That throughput paid for the seeds, ablations and exploiters.
- **Recurrent PPO with an asymmetric critic.** Fog of war makes the duel partially observable, so the policy carries a GRU, and the critic also sees the hidden opponent during training.
- **One simulator for training and play.** The web server steps the same environment code on CPU, so play matches training.
- **Two duel rule sets.** Classic rules keep the research runs controlled. Arena rules match the reference programs: volleys, five ricochets and full information.
- **Runs extend themselves while they still improve.** A run adds 50% more steps, up to twice its budget, while its validation curve still climbs.
- **Exploitability is measured directly.** Each frozen policy faces an exploiter trained only to beat it, following Gleave et al. (2020).

[docs/methods.md](docs/methods.md) gives the reasoning behind each decision, [docs/design.md](docs/design.md) is the original design with the rejected alternatives, and [docs/iterations.md](docs/iterations.md) logs the changes that evaluation results forced.

## Repository layout

```
README.md           this overview; SETUP.md: install, train, evaluate; ATTRIBUTION.md: AI use,
                    libraries, data and papers
carom.sh            one command for the everyday tasks: setup, play, notebooks, check, clean
requirements.txt    pinned dependencies exported from uv.lock (pyproject.toml declares them)
configs/            Hydra configs: train.yaml, selfplay/, model/, reward/, maps/
src/carom/
  env/              vectorized arena physics, sensors, maps, spawns, rewards, CSRL and OmniReset
                    start states, free-for-all deathmatch, ballistic sight, System 0
  models/           model registry: EntityGRU, MLP+GRU, MLP frame stack, Q-network
  rl/               recurrent PPO, GAE, self-play samplers, league, snapshot pool, DQN,
                    imitation (DAgger), run extension
  agents/           scripted bots (BFS navigation) and the LLM code-writing loop + sandbox
  eval/             tournaments, Bradley–Terry Elo, exploiters, generalization, dodge test, deathmatch
  analysis/         rollout collection, linear probes, counterfactuals, sparse autoencoder, failure taxonomy
  web/              FastAPI server, game sessions, deathmatch showcase, rate limiting, static client
  cli/              command-line entry points (train, queue, eval, analyze, export, web, codegen, ...)
scripts/            job lists for the GPU queue and the launch scripts for Arena v2, System 0, the
                    stress test and the adversarial-map search; clarity_report.py
data/               maps (generator output + checksums), results/ (JSON); the web app adds
                    human_games/ when people play
models/             the trained checkpoints and registry.json, the web app's lineup
                    (models/README.md says which checkpoint is which)
notebooks/          01 training curves, 07 the stress test, 08 the ten-pass results analysis,
                    09 adversarial maps; they read only data/results/
videos/             the demo and the technical walkthrough (videos/README.md)
docs/               the full results, methods, analysis and design; docs/README.md is the index
```

**Arena v2 and System 0 modules.** A module named `brawl_*`, `*2` or `*_v2` is the seven-tank Arena v2 counterpart of the v1 module with the same stem:
- **Arena:** `env/brawl*.py` (arena, maps, observations, physics, sensors, rendering), `env/items.py` and `env/item_*.py` (power-ups), and `env/drills.py` (dodge drills).
- **System 0:** `env/system0.py` (the batched torch shield used in training), `env/system0_np.py` (its NumPy twin, used by the web app), `env/system0_hazards.py`, `env/aim.py` (the aim layer), `env/rehearsal*.py` (maneuver rollouts), `env/reflex.py` (the older 9-move reflex) and `eval/oracle.py` (the escapability oracle).
- **Learning:** `rl/brawl_trainer.py` (Arena v2 PPO), `rl/imitation2.py` (Arena v2 imitation) and `models/entity_gru2.py`.
- **Evaluation:** `eval/brawl_match.py`, `eval/dodge2.py` and `cli/lineup.py`.
- **Command line:** `cli/brawl_train.py` (with the reward presets), `cli/dodge2.py`, `cli/imitate2.py` and `cli/codegen2.py`.
- **Web:** `web/brawl_*.py` (showcase and duel sessions) and `web/custom_map.py` (the map editor).
