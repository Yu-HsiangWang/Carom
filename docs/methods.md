# Methods and design decisions

How the tanks learn (on-policy PPO, off-policy DQN, imitation), how their training data is sampled, what they are rewarded for, and why the system is built the way it is. The README summarizes each in a line.

## Learners, sampling, rewards and imitation

Every tank learns with one of three methods: on-policy RL, off-policy RL, or imitation. They draw their data through four kinds of sampling and optimise one of the rewards below. Values are the defaults in `configs/train.yaml` unless a job file overrides them.

**On-policy RL: PPO, used by every RL tank.** Written from scratch (`rl/ppo.py`, `rl/gae.py`, `rl/trainer.py`; `rl/brawl_trainer.py` for Arena v2).
- **The update cycle:** each iteration collects a fresh 64-step rollout from every arena (8,192 arenas × 2 tanks, about 1.05M agent-steps), runs one update on it and discards it. The probability ratios refer to the policy that collected the data, which is what makes it on-policy.
- **The objective:** GAE with γ = 0.995 and λ = 0.95, a clipped surrogate with ε = 0.2, and an unclipped value loss 0.5·(V − R)².
- **Epochs and minibatches:** up to 2 epochs per batch, stopping early when the mean approximate KL passes 0.03. Rollouts are cut into 32-step chunks that restart from the GRU state saved during collection, then shuffled into 16 minibatches.
- **Optimization:** Adam at 3e-4 with a 10-iteration warmup and cosine decay to 3e-5; an entropy bonus from 0.003 down to 0.001; gradient norm clipped at 0.5; bf16 on the GPU.
- **The network:** recurrent (a GRU core), except the frame-stack MLP of the architecture comparison and the PPO arms of the learner and start-state study, which use a 4-frame stack like the DQN.

**Off-policy RL: DQN, only in the learner and start-state study.** Also from scratch (`rl/dqn.py`, `rl/dqn_trainer.py`, `rl/replay.py`).
- **The network:** a dueling Q-network over the 54 joint actions, on a 4-frame stack.
- **Replay:** a buffer of about 2.1M transitions, sampled uniformly. The learner updates during collection on transitions that older ε-greedy policies generated and bootstraps from the greedy target, which is what makes it off-policy. Its 5-step returns carry no importance correction.
- **Targets and optimization:** double-DQN targets from a target network copied every 2,000 gradient steps; Huber loss; Adam at 3e-4, gradient clip 10, batch 4,096, 8 gradient steps per arena step.
- **Exploration:** each arena keeps a fixed ε from an Ape-X ladder, ε_i = 0.4^(1 + 7i/(N − 1)), running from 0.4 down to 0.0007.
- **Result:** every PPO run in that study beat every DQN run ([evaluation §2](evaluation.md#2-ablations-what-else-changes-robustness), `train_onpolicy_vs_offpolicy.png`).

**Imitation: behaviour cloning and DAgger (Dodger).** `rl/imitation.py` (duels, the Dodger imitation) and `rl/imitation2.py` (brawls, the Arena v2 training).
- **The teacher:** an LLM-written program, Claude's Arena program in the Dodger imitation and Claude·Fable in the Arena v2 training. It labels every step in shadow mode.
- **The DAgger rounds:** round 0 is behaviour cloning on episodes the teacher drives. In round r the teacher drives an episode with probability 0.5^r and the student drives otherwise. Labels from every round are kept, so the dataset grows (65,536 → 262,144 states over the four rounds of the Dodger imitation).
- **The loss,** summed over the four action heads: squared error between the student's probabilities and the teacher's one-hot action (the shipped Dodger), or cross-entropy (the comparison arm of the Dodger imitation). Training uses 32-step truncated backpropagation through time and Adam at 1e-3.

**Sampling.**
- **Opponents** (`rl/samplers.py`, `rl/league.py`, `rl/pool.py`):
  - Naive plays its latest self.
  - FSP plays itself with probability 0.2, otherwise a uniformly drawn past snapshot.
  - PFSP plays itself with probability 0.2, otherwise snapshot i with weight (1 − p_i)², where p_i is the learner's running score against i.
  - The league runs a main agent (PFSP plus 35% self-play), a main exploiter that plays only the live main agent, and a league exploiter (PFSP). An exploiter resets once it scores above 0.7.
  - A snapshot joins the pool every 10 iterations.
  - The learner and start-state study used a fixed pool: scripted bots half the time, otherwise three frozen policies from the self-play scheme comparison. The champion run and the Arena v1 training mixed in scripted bots 15% of the time.
- **Start states:**
  - Mirror-symmetric fair spawns by default.
  - CSRL (`env/csrl.py`), used in the champion run and the learner and start-state study, rejection-samples a firing solution as the goal. The episode starts at the valid candidate nearest to a point between spawn and goal, t ~ U(0, α), and α grows during training.
  - OmniReset (`env/omnireset.py`), used by RL·Omni in the Arena v1 training, keeps 25% fair spawns. It draws the rest from drill regions (contact, aim, near-kill, dodge, bank shots, volleys), weighted toward the regions the policy wins about half the time.
- **Maps:** a random training map per episode. The duel bank has 20,000 train, 2,500 validation and 2,500 test maps, plus 2,500 unseen mazes; Arena v2 has 4,000/400/400 maps.
- **Domain randomization:** per-tank speed, turn and turret scales in [0.85, 1.15], up to one step of action delay, and lidar noise σ 0.02. It is off in the System 0 training and for Dodger v2.

**Rewards.**
- **Duels are zero-sum** (`env/rewards.py`, `env/arena.py`):
  - Binary scores +1 for a win and −1 for a loss at the end (0 for a draw).
  - Shaped (`reward=shaped`, "sparse" in the tables) adds 0.2 × (damage dealt − damage taken), annealed to zero over the first half of training.
  - Dense adds a potential-based term on top of shaped (Ng et al. 1999): Φ = 0.1·max(0, cos aim error)·line-of-sight − 0.1·[outside the safe zone], never annealed.
  - The config file named `sparse` is the binary reward under an older name.
- **Arena v2 brawls are not zero-sum** (`env/brawl.py`):
  - Every preset pays 1 per kill, −1 per self-kill and a death cost.
  - Depending on the preset (`cli/brawl_train.py`), it adds 0.2 × (dealt − taken) annealed, a bonus for leading at the end, and 0.2 per power-up.
  - The death cost is 0.3 in stage 1 of the Arena v2 training, 1 in stages 2–3 (the `kda` preset) and 0.5 in the System 0 training (`hunt`).

## Design decisions

- **The simulator runs on the GPU.** All arena state lives in PyTorch tensors, so one call steps every arena. Measured during development with the policy included, the GPU reached 684,836 steps/s with 8,192 arenas, against 15,746 steps/s for the best CPU setting on the same machine (256 arenas; the CPU was shared with other users' jobs). That gap is what paid for seeds, ablations, and twelve exploiters (recorded in `data/results/throughput.json`). JAX would have been faster still, but its jit debugging risked the schedule and the web app would have needed a second implementation.
- **PPO from scratch, with memory.** Fog of war makes the game partially observable, so the policy carries a GRU. The critic additionally sees the hidden enemy during training (Pinto et al. 2018), and the actor never does.
- **One simulator for training and play.** The web server steps the same environment code on CPU, so there is no train/play mismatch. It also gives the app a place for rate limiting, structured logs, `/healthz` and `/metrics`, and a model cache.
- **Two rule sets.** Classic rules keep the research runs controlled. Arena rules match the reference programs: volleys, five ricochets, full information. They also make hiding behind walls unsafe, which is meant to stop the camping we saw in 1-bounce deathmatches. A ballistic sight feature tells each RL tank which turret angles would hit the enemy within 2 s, off walls included. Its virtual shells agree with real ones in 200 of 200 random states, at a cost of about 14% in GPU step time.
- **Runs extend themselves while still improving.** Budgets follow the sample needs reported in SediBY571's reproduction ([docs/design.md](design.md) §18), scaled to one shared GPU. A run whose validation curve still climbs at the end gets +50% more steps, up to 2× (`src/carom/rl/extend.py`).
- **Measure exploitability directly.** Win rate against a fixed field hides blind spots, so each frozen policy faces an exploiter trained only to beat it, following Gleave et al. Dodge drills are scored against a ceiling, the best constant move, so a score can be read against what is physically possible (TBD: the ceiling is not yet computed by `carom-eval dodge`).

The full design, including rejected alternatives, is in [docs/design.md](design.md). [docs/iterations.md](iterations.md) logs the changes that evaluation results forced.
