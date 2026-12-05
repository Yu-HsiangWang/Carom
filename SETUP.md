# Setup

Everything runs with [uv](https://docs.astral.sh/uv/) and Python 3.12. Playing the web app needs **no GPU**. Training at full scale uses one CUDA GPU (we used an RTX 4090).

## 1. Install

```bash
git clone https://github.com/Yu-HsiangWang/Carom.git carom && cd carom
./carom.sh setup             # = uv sync: creates .venv with the pinned dependencies (uv.lock)
```

`carom.sh` wraps the everyday commands (`./carom.sh help` lists them). Each is a plain `uv` command you can also run yourself:

| `./carom.sh …` | What it does | Plain command |
|---|---|---|
| `setup` | install Python 3.12 and the pinned packages | `uv sync` |
| `play` | start the web app on port 8000 (extra options go to `carom-web`) | `uv run carom-web` |
| `notebooks` | re-run the four notebooks in the project environment; figures go to `docs/figures/` | `uv run python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.record_timing=False notebooks/*.ipynb` |
| `check` | lint, type check, then the code clarity report (signals from the [code-simplification skill](https://github.com/addyosmani/agent-skills/tree/main/skills/code-simplification): long functions, deep nesting, generic names, one-line syntax; it reports and never edits) | `uv run python -m ruff check .`, `uv run python -m mypy src scripts`, `uv run python scripts/clarity_report.py` |
| `clean` | delete `__pycache__`, `.mypy_cache`, `.ruff_cache`, `.pytest_cache` and `.ipynb_checkpoints` folders | |

Without uv: `python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && pip install -e .`. The local Qwen code generator also needs the optional `llm` extra: `pip install -e ".[llm]"`.

## 2. Play against the trained agents (no GPU needed)

The trained networks ship in `models/`. `models/registry.json` lists them and Claude's two programs, which stay in `data/results/codegen_v2/`.

```bash
./carom.sh play              # = uv run carom-web; e.g. ./carom.sh play --port 8001
```

Open <http://localhost:8000>. There are three modes:

- **Showcase:** 3-minute matches for up to seven tanks, with respawns, kills and deaths on the scoreboard, and a kill feed. The preset **The lineup** fills the match with the showcase tanks (Claude's two programs, the two nets trained with System 0's dodge and aim, and Omni, Sparse and Binary from the Arena v2 training); a registry that lists training checkpoints adds **Generations** (one RL tank from six points in its training, 0–100%, in a single match).
- **Watch:** a duel between any two agents.
- **Play:** you against an agent. W/S drive, A/D turn, the mouse aims, and a click or Space fires.

Matches use the Arena rules (volleys of up to five shells, five ricochets, full information). A network trained under the classic rules needs those rules instead: single shells, one ricochet, and fog of war in Play mode. The shipped registry lists only Arena tanks; a registry that lists classic-rules networks puts them in a folded "Research · classic rules" group, and the picker does not mix the two groups.

The **Live** button opens the right-hand column. It follows one tank: click the tank, its chip or its scoreboard card, or choose **Auto** to follow the tank in the most danger. The column shows a zoomed lens with the tank's nine rehearsed dodge moves, what it sees, what it is weighing, the keys it pressed, and a running log. **Controls** hides the left column.

Games you finish in Play mode are appended to `data/human_games/games.jsonl`: outcome, opponent, map, duration, shots and hits, with no personal data. To summarize them into `data/results/human_games.json` and refresh the play-test table in `docs/evaluation.md` (§6):

```bash
uv run carom-report
```

## 3. Reproduce the experiments

1. **Map bank.** Deterministic; the files are committed, so this step is optional.

   ```bash
   uv run carom-make-maps --seed 0 --out data/maps/maps_v1.npz --extra-mazes 5000
   ```

2. **One training run.** Hydra overrides select the scheme, model, reward, and maps.

   ```bash
   uv run carom-train exp=E1 tag=E1_pfsp_s0 selfplay=pfsp seed=0
   ```

   Options:
   - `selfplay=naive|fsp|pfsp|league|fixed`;
   - `model=entity_gru|mlp_gru|mlp_stack|q_stack`;
   - `reward=binary|shaped|dense`. `shaped` (win/loss plus ±0.2 per hit, annealed away) is the reward the evaluation tables call *sparse*. The config named `sparse` is an older name for `binary`.
   - `maps=all|blocks|all_mazes`.

   One 250M-step classic-rules run takes about 25 minutes alone on an RTX 4090, or about an hour when 4 share the GPU. Runs resume automatically from `runs/<tag>_*/trainer_state.pt`.

3. **The research grid** (classic rules). Uses the idempotent job queue.

   ```bash
   uv run carom-queue scripts/jobs/hyperparameters.txt --max-parallel 4   # hyperparameter sweep
   uv run carom-queue scripts/jobs/selfplay_schemes.txt scripts/jobs/architectures.txt scripts/jobs/rewards.txt --max-parallel 4
   # then: an exploiter for each self-play policy, the dense reward, the PPO/DQN x CSRL study, champions, drills
   uv run carom-eval make-exploit-jobs --targets runs/E1_*/final.pt --budget 75000000 --out scripts/jobs/exploiters.txt
   uv run carom-queue scripts/jobs/rewards_dense.txt scripts/jobs/learner_start_states.txt scripts/jobs/exploiters.txt --max-parallel 3
   uv run carom-queue scripts/jobs/champion.txt scripts/jobs/drill_arm.txt --max-parallel 2
   ```

4. **The Arena showcase tanks.**

   ```bash
   uv run carom-queue scripts/jobs/arena_v1.txt --max-parallel 3        # RL·Binary, RL·Sparse, RL·Dense
   uv run carom-queue scripts/jobs/arena_v1_omni.txt --max-parallel 1   # RL·Omni (dense reward + OmniReset drills)
   uv run carom-queue scripts/jobs/arena_v1_omni_fan.txt --max-parallel 2   # fan-drill fine-tune + control; needs E10_omni's final.pt
   ```

   Measured times with three runs sharing the RTX 4090:
   - RL·Dense (0.6B steps): 7.8 h;
   - RL·Omni (1B): 11 h;
   - RL·Binary and RL·Sparse (1.5B each, including RL·Sparse's automatic extension): about 16 h.

   **Dodger** imitates Claude's Arena program on the CPU (behaviour cloning + DAgger):

   ```bash
   uv run carom-imitate --teacher data/results/codegen_arena/claude/p4_simulate/best.py --loss mse
   ```

5. **Arena v2 tanks.** Three stages on the GPU box. Each continues from the one before, so start a stage once the previous one has finished. The scripts default `PY` and the folder of Arena v1 runs to the paths on our 4090, and stage 1 names our four Arena v1 run folders (`E10_<name>_<timestamp>`), so set all of these for your machine first (see the top of `scripts/arena_v2_stage1.sh`). A crashed job does not stop a stage script, which still prints "done", so check each `runs/E12_*.log` before starting the next stage.

   ```bash
   tmux new-session -d -s arena_v2_stage1 "bash scripts/arena_v2_stage1.sh"   # seven-tank deathmatch, kills = points; warm-starts from the Arena v1 runs
   tmux new-session -d -s arena_v2_stage2 "bash scripts/arena_v2_stage2.sh"   # adds power-ups (kda reward)
   tmux new-session -d -s arena_v2_stage3 "bash scripts/arena_v2_stage3.sh"   # adds dodge drills: a 1-, 3- or 5-shell volley about every 6 s
   ```

6. **System 0 tanks.** Six 400M-step runs from the Arena v2 finals, with a league of the 12 Arena v2 nets in half the arenas. The play-only arm trains without System 0 (it joins at play time). The in-training arm passes every tank's keys through System 0 during training, in `dodge` or `aim` mode.

   ```bash
   tmux new-session -d -s system0_play_only "bash scripts/system0_play_only.sh"   # from stage-1 Omni and stage-3 Sparse
   tmux new-session -d -s system0_in_training "bash scripts/system0_in_training.sh \
     omni1_dodge:runs/E12_omni_s1/final.pt:dodge omni1_aim:runs/E12_omni_s1/final.pt:aim \
     sparse3_dodge:runs/E12_sparse_s3/final.pt:dodge sparse3_aim:runs/E12_sparse_s3/final.pt:aim"
   ```

   The System 0 tables in `docs/evaluation.md` come from the dodge test and the lineup tournament. Both read a registry you write by hand: a JSON list like `models/registry.json`, with one entry per net. For the three lineup settings, set every entry's `system0` to `off`, `dodge` or `aim`, and give each run its own `--out`. The System 0 scripts use the same `PY` default as the Arena v2 scripts and expect the twelve Arena v2 finals under `runs/`.

   ```bash
   uv run carom-dodge2 --registry <registry.json> --drills 256 --shields off,system0 --oracle \
     --split test_id --seed 0 --out data/results/dodge_v2_system0_nets.json
   uv run python -m carom.cli.lineup <registry.json> --arenas 48 --seconds 120 --items 1 \
     --seed 7 --split val --out data/results/system0_lineup_system0_nets_dodge.json
   ```

7. **LLM code-writing agents.**
   - Claude needs an Anthropic API key: copy `.env.example` to `.env` (gitignored) and fill in `ANTHROPIC_API_KEY`.
   - Qwen runs locally and needs `uv sync --extra llm` and a GPU with about 16 GB free.

   ```bash
   uv run carom-codegen --llm claude --rounds 4    # classic rules, three prompt designs, ~$2
   uv run carom-codegen --llm claude --rules arena --prompt p4_simulate --rounds 6 \
     --games 32 --opponents chaser sniper kiter          # the Arena-rules program, ~$1
   uv run carom-codegen --llm qwen --rounds 4
   ```

   Generated programs run in a sandbox: AST whitelist, restricted builtins, a separate process, memory and time limits.

8. **The stress test: stronger attackers and a patch** (needs the finished runs of the self-play policies and the exploiter test under `runs/`; see [docs/stress_test.md](docs/stress_test.md) to copy them from the GPU box).

   ```bash
   STRESS_TEST_GPUS=0,1,2,3 STRESS_TEST_PARALLEL=8 bash scripts/stress_test.sh all    # or just: bash scripts/stress_test.sh all
   ```

   About 8 h on one RTX 4090 with 3 jobs at a time, under 3 h on four GPUs. `carom-queue --gpus 0,1` spreads any job list over several GPUs.

   **The follow-up** (same runs needed, plus the stress test's `data/results/stress_test_attack.json`): 60 exploiters of 75M steps that separate the network from the starting weights and add attacker seeds.

   ```bash
   bash scripts/stress_test.sh followup     # writes data/results/stress_test_followup.json
   ```

9. **Adversarial maps** (needs the finished runs of the self-play policies under `runs/`). An evolutionary search for the map each self-play policy plays worst on, re-scored with fresh games, then every policy on every found map ([docs/adversarial_maps.md](docs/adversarial_maps.md)). No training: about 1–2 h on one GPU.

   ```bash
   bash scripts/adversarial_maps.sh all          # data/results/adversarial_maps.json, data/maps/adversarial/*.json
   ```

10. **All evaluations.** Each evaluation writes its file in `data/results/`. `carom-eval` runs the tournaments, the tests on held-out maps and perturbed physics, the exploiter scoring, the deathmatches and the dodge test (`tournament`, `generalization`, `perturb`, `exploit-final`, `deathmatch`, `dodge`); `carom-analyze` runs the error taxonomy, rollout collection, probes, counterfactuals and sparse autoencoders (`errors`, `collect`, `probes`, `counterfactual`, `sae`). `carom-export-models --list-entries` lists the finished runs under `runs/`, and `carom-export-models --tournament` rebuilds `models/registry.json` from the tournaments, which replaces the shipped showcase registry (`git checkout models/registry.json` restores it).

   ```bash
   uv run carom-eval --help        # each subcommand's options: uv run carom-eval <subcommand> --help
   uv run carom-analyze --help
   ```

11. **Gameplay clips.** Renders one duel between registry agents or the scripted bots (`random`, `chaser`, `sniper`, `kiter`) to MP4 or GIF, in a few seconds on a CPU.

    ```bash
    uv run carom-render --a chaser --b kiter --map test_ood:3 --out videos/clips/duel.mp4
    ```

    Add `--fog-for 0` to dim what tank 0 cannot see, or `--lidar` to draw tank 1's lidar beams.

12. **Figures.** The notebooks read only `data/results/`. This re-runs them in the project environment (Python 3.12 from `uv.lock`) without per-cell timing, so a notebook whose results did not change stays byte-identical:

    ```bash
    ./carom.sh notebooks
    ```

## 4. Remote GPU workflow (what we used)

We copied the repository to the GPU box with `rsync`. Code was mirrored; results were copied additively and never deleted. Jobs ran in tmux on the box. Results and exported models came back the same way, plus each run's `metrics.csv`, `config.yaml` and `events.jsonl` into `runs/`.

## 5. Troubleshooting

- **`./carom.sh: Permission denied`.** Run `chmod +x carom.sh` once, or call it as `bash carom.sh …`.
- **The web app says "rejected: too many games".** It allows 5 new games per minute per client; wait a minute.
- **Claude calls fail with an authentication error.** Check that `.env` exists in the repository root and contains `ANTHROPIC_API_KEY`.
- **CUDA out of memory with several concurrent runs.** Use a lower `--max-parallel`. A classic-rules run (8,192 arenas) needs about 4–4.5 GB; an Arena run (4,096 arenas) about 3.3 GB.
