# Attribution

## Ideas and papers this project builds on

- **Self-play and leagues**
  - Bansal et al., *Emergent Complexity via Multi-Agent Competition*, ICLR 2018.
  - Heinrich, Lanctot & Silver, *Fictitious Self-Play in Extensive-Form Games*, ICML 2015.
  - Lanctot et al., *A Unified Game-Theoretic Approach to Multiagent RL*, NeurIPS 2017.
  - Vinyals et al., *Grandmaster level in StarCraft II using multi-agent RL*, Nature 2019. Source of prioritized fictitious self-play and the main/exploiter league.
- **Exploitability and adversarial policies**
  - Gleave et al., *Adversarial Policies: Attacking Deep RL*, ICLR 2020.
  - Wang et al., *Adversarial Policies Beat Superhuman Go AIs*, ICML 2023.
- **RL algorithms and tricks**
  - Schulman et al., *Proximal Policy Optimization Algorithms*, 2017.
  - Schulman et al., *High-Dimensional Continuous Control Using GAE*, ICLR 2016.
  - Huang et al., *The 37 Implementation Details of PPO*, ICLR Blog Track 2022.
  - Pinto et al., *Asymmetric Actor Critic for Image-Based Robot Learning*, RSS 2018.
  - Ng, Harada & Russell, *Policy invariance under reward transformations*, ICML 1999. Basis of the dense reward.
- **Off-policy learning (the DQN of the learner and start-state study, written from scratch)**
  - Mnih et al., *Human-level control through deep reinforcement learning*, Nature 2015. Experience replay and target networks.
  - van Hasselt, Guez & Silver, *Deep Reinforcement Learning with Double Q-learning*, AAAI 2016.
  - Wang et al., *Dueling Network Architectures for Deep RL*, ICML 2016.
  - Horgan et al., *Distributed Prioritized Experience Replay* (Ape-X), ICLR 2018. Source of the per-actor ε ladder.
  - Hessel et al., *Rainbow: Combining Improvements in Deep RL*, AAAI 2018. Source of the n-step returns.
- **Reset curricula**
  - Toussaint, Braun, Jordana, Auddy, Cobo-Briesewitz, Shcherba, Burghoff & Carpentier, *Combining Constrained Sampling and Reinforcement Learning for Manipulation* (CSRL), CoRL 2026; code at `github.com/LIS-TU-Berlin/csrl`. We adapted its constrained sampling, projected interpolation (their Eq. 9) and linear α schedule from `CSRL_resetter.py` to tank duels, and also tested it with on-policy PPO. The mapping is in `docs/design.md` §17.
  - Florensa et al., *Reverse Curriculum Generation for Reinforcement Learning*, CoRL 2017.
- **Interpretability**
  - Bricken et al., *Towards Monosemanticity*, Anthropic 2023.
  - Cunningham et al., *Sparse Autoencoders Find Highly Interpretable Features in Language Models*, ICLR 2024.
- **LLMs writing policies**
  - Liang et al., *Code as Policies*, ICRA 2023.
  - Ma et al., *Eureka: Human-Level Reward Design via Coding LLMs*, ICLR 2024.
- **Rating**
  - Hunter, *MM algorithms for generalized Bradley–Terry models*, Annals of Statistics 2004.

The idea of LLM-controlled tanks dueling in a maze came from viral short videos (Douyin) that Henry Bao shared as inspiration. No code, art, or assets were taken from them; the game, maps, visuals, and all code here are original.

## Libraries

All are installed from PyPI and pinned in `uv.lock` / `requirements.txt`:
- **ML and RL:** PyTorch (BSD), NumPy (BSD), scikit-learn (BSD), Gymnasium (MIT).
- **Experiment infrastructure:** Hydra and OmegaConf (MIT), TensorBoard (Apache-2.0), pandas (BSD), Matplotlib (PSF-style), Pillow (HPND), imageio and imageio-ffmpeg (BSD).
- **Web app:** FastAPI (MIT), Uvicorn (BSD).
- **LLM agents:** the Anthropic Python SDK (MIT), python-dotenv (BSD), and Hugging Face Transformers / Accelerate (Apache-2.0; the optional `llm` extra, pinned in `uv.lock` only).

The web client loads two fonts from Google Fonts: Outfit and IBM Plex Sans (SIL Open Font License).

Models used:
- **Claude Sonnet 5.5**, through the Anthropic API.
- **Claude Opus 5.5** and **Claude Fable 5.2**, through the Anthropic API: they wrote the two Arena v2 programs the web app plays (`data/results/codegen_v2/`, `carom-codegen2`).
- **Qwen2.5-Coder-7B-Instruct** (Apache-2.0), with local inference.

## How AI development tools were used

**In short.** The two of us set the direction and Claude wrote most of the code:

1. **We chose the ideas and the direction.** Henry Bao and Vito Wang chose the research question (how exploitable self-play controllers are, and which training choices change that), the methods to compare (opponent-sampling schemes, network architectures, PPO versus DQN, reward functions, start states, imitation, LLM-written controllers, a runtime shield) and the experiments that test them. Claude sometimes proposed a design for an idea we brought to it. We decided whether to adopt it, and the sections below say where that happened.
2. **Claude wrote the PyTorch code.** We described each method, and Claude Code (Claude Opus 5.5) implemented it in PyTorch: the GPU-batched simulator, the networks, PPO with GAE, DQN, the self-play samplers and the league, and the evaluation and analysis code. We ran the code and read the results. When something was wrong, we identified the problem and proposed how to fix it or which direction to take next, and Claude then implemented that change. The problems that had to be fixed are listed below.
3. **Claude helped us queue jobs on a shared GPU.** Training ran on a lab GPU that other people were also using, so our jobs could not all start at once. Claude wrote the job queue `carom-queue` (`src/carom/cli/queue.py`). It runs a list of training jobs with a cap on how many run at the same time (`--max-parallel`), skips jobs that have already finished, so an interrupted queue can be restarted, and records pending, running, done and failed jobs in `status.json`. Its `--gpus` option sends each new job to the GPU running the fewest of our jobs. Claude also launched the job lists on the GPU machine, checked how much GPU memory other people's jobs were using, and set the number of parallel jobs so that ours fit beside them (a classic-rules run needs about 4–4.5 GB, see `SETUP.md`).

The details follow, starting with Henry's sessions and then Vito's parts.

**Tool.** Claude Code (Claude Opus 5.5), working in the repository with Henry Bao, who chose the direction and made the key decisions in those sessions:
- the problem: self-play RL instead of LLM tank agents;
- the LLM opponents, and having them write code;
- the white broadcast UI;
- the three reward designs: binary, sparse, dense.

**What was generated.** Claude Code wrote, test-first:
- the design doc and implementation plan;
- most of the source code: environment, physics, sensors, PPO, self-play and league, evaluation, analysis, web app, LLM code-writing harness;
- the job scripts, drafts of these documents, and a test suite that was removed before submission.

**What had to be debugged or reworked**, with the evidence that caught each problem (details in `docs/iterations.md` and the git history):
1. **Passive standoffs.** The first smoke run's draw rate rose from 0.001 to 0.49 once hit shaping annealed away. We added a shrinking safe zone and re-ran.
2. **Memory.** One training run used 17 GB of GPU memory. Gradient accumulation brought it to about 4 GB, and a unit test confirmed that the gradient was unchanged.
3. **Speed.** Profiling showed wall collision resolution took 61% of each web tick (p95 96 ms against a 66.7 ms budget). Vectorizing it cut p95 to 26 ms and sped up GPU training by about 50%.
4. **Hyperparameters.** The default entropy bonus was too high. The hyperparameter sweep chose 0.003 over 0.01; the winner beat every alternative head-to-head on validation maps.
5. **Observation size.** The observation came out 128-dimensional instead of the planned 134. The rotation-invariance test caught it.
6. **Lost game records.** A race in the web server could drop human-game records. A test exposed it, and the fix records each game before sending the end frame.
7. **LLM sandbox.** The sandbox and the secrets handling were tightened after hooks and tests flagged risky patterns.
8. **Code sync to the GPU box.** A GPU smoke test failed with `No module named tankleague.models.q_stack`. The rsync pattern `--exclude models`, meant for the exported-models folder, also matched `src/tankleague/models/` (the package's name at the time), so new model files were never copied. Checksums showed that only that day's edits were affected. The fix anchored the excludes (`/models`).
9. **Deathmatch deployment.** Duel-trained policies read the episode clock. A 4-match check compared restarting each tank's clock at respawn with starting it at the zone phase. RL·FSP's K/D was 0.95 versus 0.69, so the restart was kept (`docs/iterations.md`).
10. **Sandbox memory limit on Linux.** The final evaluation run on the GPU box disabled every LLM-written program with a `MemoryError`. The sandbox's worker process loads torch through the package (4.4 GB of address space on Linux) before applying an absolute 1 GB limit, and macOS ignores that limit, so local runs never failed. The budget is now relative to what the worker already maps, with Linux tests for a real program and for a memory hog (`docs/iterations.md`, entry 12).
11. **Qwen on transformers 5.** The local Qwen run downloaded its weights, then crashed on its first model call without writing a program. The GPU box has transformers 5, whose chat template returns a dictionary (token ids plus attention mask) where version 4 returned a tensor of token ids, and the backend passed that dictionary to `generate` as if it were the tensor. The backend now asks for the dictionary and unpacks it. A test ran Qwen's real tokenizer and chat template with a tiny random model of the same architecture.

**Final cleanup (3 December).** Claude Code (Claude Opus 5.5) made a last pass under Henry Bao's direction, so that the code reads like ECE 386 homework:
- It restyled `src/` with plain loops, `Args:` and `Returns:` docstrings, and numbered steps. At Henry Bao's request, it removed the test suite and code that nothing used, and it replaced experiment codes with names.
- It added `carom.sh` and `scripts/clarity_report.py`. The report lists the warning signs from the code-simplification skill by Addy Osmani (`github.com/addyosmani/agent-skills`).
- It split long functions, flattened deep nesting and renamed vague variables in `src/`, using that skill. It also removed an unused flag from `ppo_loss` and a one-line wrapper around `compute_gae`.
- It added the AI-attribution comments to every code file.

Each change had to leave behaviour unchanged. Fingerprint scripts compared each package's outputs with the previous commit. A 5-update training run and a seeded dodge test gave identical metrics, weights and outputs. The removed test suite gave the same result on every test before and after (443 passed).

**What each team member did.** *(to be completed by each member: e.g., testing and playing the game, recording the videos, reviewing results, editing documents)*

**Stress test (Yu-Hsiang (Vito) Wang).** *Draft; Vito completes it after the GPU runs.*
- **Tool.** Claude (Claude Opus 5.5, in the Claude app). Vito asked for a substantial ML contribution that fits the project's research question. Claude read the repository and proposed the stress-test design: stronger attackers to test the §1 ranking, an adversarial fine-tune with a matched control, and a fresh re-attack. Vito reviewed and adopted it.
- **What was generated.** Claude wrote `selfplay=harden` (`HardenSampler` in `src/carom/rl/samplers.py`, `_harden` in `src/carom/rl/trainer.py`, `configs/selfplay/harden.yaml`), `src/carom/eval/hardening.py`, `src/carom/cli/stress_test.py`, `scripts/stress_test.sh`, the `--gpus` option of `carom-queue`, `notebooks/07_stress_test.ipynb` and `docs/stress_test.md`.
- **What was checked or fixed before the GPU runs.**
  1. The whole pipeline (attack, harden, re-attack, report) ran end to end on CPU with tiny networks and budgets, using two stand-in victims, before any GPU time was spent.
  2. The first report reused one controller cache for every victim, keyed by `orig` / `adv` / `ctl`. That would have played the first victim's networks in every later row. Code review caught it before the first run, and controller ids now include the victim.
  3. mypy flagged loosely typed dictionary access in the report's summary line, and ruff a nested condition. Both were rewritten.
- **What Vito ran, verified and changed:** TBD.

**Map editor (Yu-Hsiang (Vito) Wang).** Vito asked for a way to draw maps with the mouse in the web app. Claude (Claude Opus 5.5, in the Claude app) wrote `src/carom/web/custom_map.py` (the server-side checks), the `/api/map_rules`, `/api/map_sample` and `/api/map_check` endpoints and the `map` parameter of `/ws/play` in `src/carom/web/server.py`, `src/carom/web/static/editor.js`, and the editor's markup and styles. Checked and fixed before review:
1. The checks follow the simulator's own spawn rule. Classic and Arena v1 duels put tank 1 at tank 0's 180-degree image (`env/spawn.py`), so 16 m maps must be symmetric and have a mirrored spawn pair far enough apart. Arena v2 spawns anywhere, so 33 m maps only need to be connected.
2. A headless-browser test drew walls, sealed off a corner, undid it, saved and reloaded a map, and played Play and Showcase matches on drawn maps. It caught two problems: the editor toolbar covered the bottom rows of the grid, so it moved below the arena; and the mode switch's handler listened to every `.seg-btn`, so the editor's own buttons would also have switched the mode. The handler now listens only to the mode buttons.

**Stress-test follow-up and adversarial maps (Yu-Hsiang (Vito) Wang).** Vito asked what larger piece he could still add. Claude (Claude Opus 5.5, in the Claude app) read the repository and its results analysis and proposed two: the stress-test follow-up, which removes the confound that pass 5 of `docs/results_analysis.md` flags in the stress test (the victim-initialised attacker differs from the exploiter test's attackers in both network and starting weights), and the adversarial-map search, an evolutionary search for each self-play policy's worst map. Vito chose both.
- **What was generated.** Claude wrote `src/carom/eval/advmaps.py`, `src/carom/cli/adversarial_maps.py`, `scripts/adversarial_maps.sh`, the follow-up's additions (its job-list builder and the `arch` variant in `src/carom/eval/hardening.py`, `carom-stress-test followup-jobs`, the `followup` stage of `scripts/stress_test.sh`), `notebooks/09_adversarial_maps.ipynb`, section 4 of `notebooks/07_stress_test.ipynb` and `docs/adversarial_maps.md`.
- **What was checked before the GPU runs.**
  1. Both pipelines ran end to end on CPU, in smoke-test modes since removed, with a tiny stand-in self-play policy.
  2. Every map the search makes passes the generator's own validity check, and tests checked that mutation and crossover keep the 180-degree symmetry.
  3. Each game is credited to the map it was played on: the test counts that every game played lands on exactly one map.
  4. Both notebooks were executed on synthetic results files to check their figures; none of those numbers is in the repository.
  5. The search's own best score is biased low, so every reported adversarial-map score comes from fresh games with a new seed after the search.
- **What Vito ran, verified and changed:** TBD.
