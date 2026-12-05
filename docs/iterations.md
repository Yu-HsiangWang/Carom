# Iteration log

Each entry is a change that an evaluation result forced, written as **observed → changed → measured**. Times are US Eastern. Hashes point to the commit with the change. `TBD` marks a measurement that the final evaluation run fills in.

## 1. Passive standoffs → a shrinking safe zone (2026-11-28, smoke run)

- **Observed.** In the first naive self-play run (EntityGRU, 8,192 arenas), the draw rate climbed from 0.001 at iteration 9 to 0.21, 0.45 and 0.49 by iteration 30, and mean episode length went from 40 to 712 steps. Once the hit shaping annealed toward zero, avoiding damage was safe and a draw cost nothing. We stopped the run at 32M steps.
- **Changed.** We turned on the shrinking safe zone the design had held in reserve: from 40 s the safe square shrinks from 16 m to 4 m by 60 s, and a tank outside it loses 1 HP every 2 s (`src/carom/env/config.py:44-47`).
- **Measured.** At the same point in training (about 33M steps), the three naive self-play runs of the self-play scheme comparison had draw rates of 0.11–0.13 instead of 0.45–0.49, and the other schemes 0.015–0.08. This is not a clean A/B, because the scheme comparison also used the tuned PPO settings from entries 2 and 4. Naive self-play stayed the most passive scheme to the end (0.16–0.25 at 250M steps, against 0.020–0.025 for FSP), which became part of the comparison's result.

## 2. 17 GB per run → gradient accumulation and a smaller update (2026-11-28)

- **Observed.** The same run used 17 GB of GPU memory on a shared 24 GB card, too much to run several experiments at once. The PPO update took 78% of each iteration.
- **Changed.** Each minibatch's gradient is now accumulated over 4 micro-batches (`src/carom/rl/ppo.py:40`). A unit test confirmed that the accumulated gradient equals the full-batch one. We then profiled the number of PPO epochs and attention layers.
- **Measured.** Memory fell to 4.52 GB at the same batch size. Throughput (PFSP, 8,192 arenas): 94,034 agent-steps/s with 4 epochs and 2 attention layers, 154,762 with 2 epochs, and 199,703 with 2 epochs and 1 layer at 4.07 GB. We chose the last, 2.1× faster, which let the main queue run four 250M-step experiments on the GPU at once.

## 3. A laggy web game → vectorized wall collisions (2026-11-28)

- **Observed.** A live game against an RL agent on an M3 MacBook Air ran at 13.6 Hz instead of 15. Ticks took 34.6 ms at the median and 95.8 ms at p95, against a 66.7 ms budget.
- **Changed.** cProfile showed that pushing tanks out of walls took 4.9 s of 8.1 s over 200 ticks (61%), and the policy only 1.2 s (15%). We vectorized it: all 9 neighbouring cells at once, deepest overlap first, 3 passes (`src/carom/env/physics.py:207`).
- **Measured.** Ticks dropped to 11.7 ms at the median, 26.1 ms at p95 and 54.5 ms at p99. The GPU simulator shares this code, so training sped up too: with 8,192 arenas, environment steps went from 617,491 to 937,933 per second (+52%), and from 468,586 to 684,836 with the policy (+46%) (`data/results/throughput.json`).

## 4. An untested entropy bonus → the hyperparameter sweep (2026-11-28)

- **Observed.** The 22-run main queue was about to launch with PPO defaults (learning rate 3e-4, entropy bonus 0.01) that had never been compared with alternatives.
- **Changed.** Four configurations trained for 250M steps each and were ranked by a round robin on validation maps, 512 games per pair (`carom-select-hparams`).
- **Measured.** Learning rate 3e-4 with entropy 0.003 scored 0.689 against the others and beat each of them head-to-head (0.68, 0.73, 0.65). The default scored 0.421. Every later run uses 3e-4 and 0.003, annealed to 0.001 (`configs/train.yaml`, `data/results/hyperparameter_selection.json`).

## 5. RL loses aim duels to Claude's programs → the learner and start-state study (2026-11-28, 21:05)

- **Observed.** In 64 side-swapped duels per pairing on maze maps, RL·FSP went 26–1–37 (wins–draws–losses) against Claude's P1 program and 30–1–33 against P2, and RL·Naive went 32–1–31 against P1. Being out-aimed was the largest cause of RL non-wins: 20 of 38 and 22 of 34 against the two programs. The programs hit 20–22% of their shots, RL 16–18%. In the free-for-all, rounds stalled once only RL tanks were left.
- **Changed.** The showcase became a 3-minute deathmatch with respawns, where kills count instead of survival (`c9a1540`). The learner and start-state study tests whether a reset curriculum closes the aim gap: on- versus off-policy learning × fair spawns versus CSRL resets, binary reward, 3 seeds (`ea4d74c`, `a7fe573`). The critic and map-diversity ablations were dropped to pay for it in GPU time.
- **Measured.** In the classic tournament (means over 3 seeds), CSRL lifted PPO from 569 to 724 Elo and doubled its win rate against the 24 held-out entries (0.18 → 0.36). It did nothing for DQN (519 → 502). It did not close the aim gap. Against the bots, being out-aimed went from 0.37 to 0.44 of PPO's non-wins, because CSRL mostly removed losses to the safe zone (0.34 → 0.24). Per game, PPO was out-aimed 21% of the time with fair spawns and 18% with CSRL. The study's best arm (the drill arm of entry 7, 735) stays far below Claude's classic programs (1010–1049) (`tournament.json`, `errors_learner_start_states.json`).

## 6. Which clock a respawned tank sees (2026-11-28, 23:10)

- **Observed.** Duel-trained policies read the episode clock, which in a duel tells them when the zone starts shrinking. A deathmatch has no zone, so the clock a tank sees after respawning is a design choice.
- **Changed.** We compared two arms, each over 4 three-minute deathmatches with six tanks on maze maps. Arm A restarts each RL tank's clock at 0 when it respawns. Arm B starts it at the zone phase (40 s), where duel policies push to the centre.
- **Measured.** RL·FSP's K/D was 0.95 (35 kills, 37 deaths) in A and 0.69 (25/36) in B. RL·Naive's was 0.54 (19/35) and 0.42 (18/43). We kept A. For reference, the non-RL tanks: Claude P1 1.32 vs 1.31, Claude P2 1.24 vs 1.59, Planner 0.84 vs 0.98, Kiter 0.86 vs 0.88.

## 7. RL tanks don't dodge → incoming-fire drills (2026-11-28, 23:30)

- **Observed.** We built a dodge test: 256 standard drills on test maps, each a shot fired from 4.5–7.5 m on a collision course, with the target's hull 45–135° off the shot's path. Claude's P2 program dodged 96%, P1 77%, RL·Naive 54%, RL·FSP 42%, Kiter 34% and Planner 22%. A tank that does nothing dodges none. The causes:
  - shells fly at 6 m/s and tanks drive at 2 m/s along their hull, so a dodge needs about 4.5 m and a side-on hull;
  - fair spawns rarely create such moments;
  - a hit costs 1 of 3 HP, and under a win/loss reward that cost only shows at the end of the game.
- **Changed.** A raw hit penalty was rejected, because it changes the objective and rewards hiding. Instead, CSRL goals can be incoming-fire drills (`csrl.p_defense`, `443ee4d`). Later, RL·Omni's OmniReset bank got a dodge region with success-guided sampling (`cd5300a`).
- **Measured.** Under Arena rules (256 drills), RL·Omni at iteration 382 dodged 84–86% of single shells. RL tanks trained without drills dodged 68–73% (dense, final), 51% (binary) and 47–52% (sparse), the last two at iteration 1,145. RL·Omni differs from them in more than its drills, so the controlled comparison is the drill arm (PPO + CSRL + drills) against the PPO + CSRL arm of the learner and start-state study. On 512 single-shell drills under classic rules, the drill arm dodged 0.56 (seeds 0.51–0.66) against 0.42 (0.33–0.48), and an idle tank 0.002. The drills did not change its strength: 735 Elo against 724, and the same 0.36 win rate against held-out opponents (`dodge.json`, `tournament.json`).

## 8. Choosing RL·Omni's reward (2026-11-29, 01:50)

- **Observed.** At 250M steps (PFSP self-play, mean score against the four bots on validation maps), the sparse reward scored 0.79 over 3 seeds (0.887, 0.780, 0.691), binary 0.61 over 2 (0.704, 0.507) and dense 0.85 over 2 (0.851, 0.848).
- **Changed.** RL·Omni, the tank with the richest start states, uses the dense reward.
- **Measured.** In the Arena v1 tournament, RL·Omni (1B steps) rates 951 Elo (95% CI 898–1016) and RL·Dense (0.6B steps, the same reward without the drill bank) 747 (695–810). RL·Omni also trained longer, so the drill bank does not get all the credit. At full budget the dense reward ranks last of the three (binary 944, sparse 914), the reverse of the 250M ranking, but it also had the smallest budget (`tournament_arena.json`).

## 9. A truncated LLM reply → a length limit in the prompt (2026-11-29, 01:50)

- **Observed.** The first Arena-rules code-writing run failed: the prompt invited "a long program", and both replies hit the 32k-token output limit. We stopped it after 2 calls ($0.64).
- **Changed.** The prompt now asks for under about 800 lines, and the output limit is 64k tokens.
- **Measured.** All 6 rounds completed, and the score against the bots rose 0.849 → 0.896 → 0.932 → 0.948 → 0.958 → 0.964 for $0.94 (`data/results/codegen_arena/claude/p4_simulate/summary.json`). Self-hits caused 9 of round 1's 15 non-wins. The match report fed that back to the model: round 2 had 3 self-hits, and rounds 3–6 had none (`round_*.json` in the same folder).

## 10. Curves still climbing at the deadline → runs that extend themselves (2026-11-29, 02:27)

- **Observed.** The learning curves of the Arena v1 training were still rising as runs approached their planned budgets, and SediBY571's reproduction reports binary-reward runs still improving after 5B frames.
- **Changed.** At the end of its plan, a run now adds 50% more iterations if its monitor score over the last quarter beat the quarter before by at least 0.02 and is still below 0.97, up to twice the original budget (`src/carom/rl/extend.py`, `0239cdc`).
- **Measured.** RL·Sparse (run `E10_sparse`) extended itself from 1,908 to 2,862 iterations (1B to 1.5B steps) at 15:01. By 18:20 its last-quarter gain had fallen to −0.001, so it stops at 1.5B. RL·Omni's check at 1B (iteration 1,908) found a last-quarter gain of +0.014 (mean monitor score 0.939 → 0.954), under the 0.02 trigger, so it stopped at 1B; its `events.jsonl` has no extend event.

## 11. Single shells in training, volleys in matches → fan drills (2026-11-29, 12:50)

- **Observed.** We fired the Arena dodge drills as fans (256 drills each). RL·Omni (iteration 382) escaped 84–86% of single shells, but only 9% of 3-shell and 9% of 5-shell fans. Claude's program escaped 98.8%, 71.9% and 40.2%. A tank holding the best constant drive/turn pair would escape 99.6%, 70.3% and 31.6%, so Claude beats that ceiling on fans by switching keys mid-dodge. RL·Omni's dodge drills had only ever used single shells.
- **Changed.** RL·Omni's reset bank got a seventh region, `fan`: the dodge drill fired as a 2–5-shell volley, fanned exactly as a real volley leaves the barrel. A fan fine-tune (run `E10_omni_fan`) starts from RL·Omni's final weights and opponent pool and trains 200M more steps with it. Run `E10_omni_more` does the same without fans, as the control (`cfa89cc`).
- **Measured.** On 512 drills each, the fan fine-tune escaped 68% of 3-shell and 22% of 5-shell volleys, the control 65% and 20%, and RL·Omni itself 63% and 20%. Against 200M more steps without fans, the volley drills added 3 percentage points on 3-shell volleys and 2 on 5-shell ones. Most of the gap had closed during RL·Omni's own training: at 1B steps it already escaped 63% of 3-shell volleys, against 9% at iteration 382. In Elo the control (998) and the fan fine-tune (981) lie within each other's CIs, and both rate above RL·Omni (951). The lineup rule compares only RL·Omni with its fan fine-tune, so the six-tank lineup uses the fine-tune (`dodge_arena_fan3.json`, `dodge_arena_fan5.json`, `tournament_arena.json`).

## 12. LLM-written programs crash on the GPU box → a relative memory budget (2026-11-29, 22:35)

- **Observed.** The final evaluation run on the GPU box logged a `MemoryError` at startup for every LLM-written program, so the classic tournament played them as idle tanks (the first 125 of its 1,035 pairs). On the laptop they had always worked. The program runs in a spawned worker process, and loading that worker pulls in torch through the package: on Linux it already maps 4.4 GB of address space. The absolute 1 GB `RLIMIT_AS` it then set left no room to compile a 500-line program. macOS does not enforce `RLIMIT_AS`, which hid the bug.
- **Changed.** The worker now gives the program its 1 GB on top of what the worker already maps (`src/carom/agents/codegen/sandbox.py`). Two Linux-only tests checked both sides: a real program started, and a program that allocated 512 MB against a 128 MB budget still failed with `MemoryError`. We stopped the evaluation run and restarted it with the fix.
- **Measured.** On the box, both of Claude's real programs failed under the old limit and start under the new budget. In a short `carom-eval dodge` run there, the Arena program dodged 32 of 32 drills, against 0 for an idle tank. The restarted run's log has no `MemoryError`. Its classic tournament finished at 04:39 on 30 November: Claude's P3 and P2 programs rate 1049 and 1042 Elo, second and third of 46 entries behind PFSP seed 0 of the self-play scheme comparison (1079), and P1 rates 1010, sixth (`data/results/tournament.json`). The Arena program rates 1020, first of 13 entries in the Arena v1 tournament (`data/results/tournament_arena.json`).
