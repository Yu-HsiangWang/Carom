# Evaluation

The full results behind the README's Evaluation summary: every table, the file in `data/results/` it comes from, and its caveats. [The ten-pass analysis](results_analysis.md) re-reads these results and checks which claims hold for every seed.

Agents play under three rule sets, each evaluated on its own because the observations differ:

- **Classic rules** (the research runs: the self-play schemes, their exploiters, the ablations and the champion run): single shells with one ricochet, fog of war.
- **Arena rules v1** (the Arena v1 training and the Dodger imitation, §3): volleys of up to five shells, five ricochets, full information.
- **Arena v2** (the Arena v2 training and the System 0 training, §3b, and the web app): the v1 volleys in seven-tank brawls with power-ups and respawns.

Reported numbers come from held-out test maps: 2,500 maps from the training families (blocks, rooms, pillars) and 2,500 mazes that no research run ever saw. Apart from the Arena v2 lineups in §3b, validation maps were used only for tuning. Elo is a Bradley–Terry fit with bootstrap 95% confidence intervals, anchored so the random bot is 0 in both Elo tournaments (classic and Arena v1). Every table cites the file in `data/results/` it comes from, and `TBD` marks what is not yet measured or written.

**Training scale.** The 59 duel training runs (classic rules and Arena v1) played 25,368,234 training episodes, 181,740–356,557 in each 250M-step self-play run of §1 (the last `episodes_total` in each run's `metrics.csv`). `data/results/training_curves.json` logs all 78 training runs: about 21.6 billion agent-steps.

**Run IDs in `data/results/`.** The recorded files name each training run by an ID such as `E1_pfsp_s0` (PFSP self-play, seed 0), and this page quotes an ID where it means one recorded run. The prefix gives the experiment:

| Run ID prefix | Experiment | Section |
|---|---|---|
| `E1_` | the self-play scheme comparison | §1, §4 |
| `E2_` | the architecture comparison | §2 |
| `E3_` | the reward comparison (`E3_dense_*`: its dense-reward follow-up) | §2 |
| `E6_` | the hyperparameter sweep | §2 |
| `E7_` | the exploiter test | §1, §8 |
| `E8_` | the champion run (no final policy) | §4 |
| `E9_` | the learner and start-state study (`E9_ppo_drill_*`: the drill arm) | §2 |
| `E10_` | the Arena v1 training | §2, §3 |
| `E11_` | the Dodger imitation | §3 |
| `E12_` | the Arena v2 training (`_s1`–`_s3` are its stages, not seeds) | §3b |
| `E13A_`, `E13H_`, `E13R_` | the stress test: attack, harden, re-attack | §8 |
| `E13B_` | the stress-test follow-up | §8 |
| `E14_` | the System 0 training (`_play`: the play-only arm; `_dodge`, `_aim`: the in-training arm) | §3b |

## 1. Which self-play scheme is hardest to exploit?

The self-play scheme comparison trains the EntityGRU policy with each scheme: sparse reward (win/loss plus ±0.2 per hit, annealed away), 250M steps, 3 seeds per scheme. The exploiter test then trains a fresh MLP+GRU PPO exploiter against each frozen self-play policy. Its win rate is our exploitability measure, so lower is better.

| Scheme | Elo | Exploiter win rate ↓ | vs bots, test maps | vs bots, mazes | vs bots, perturbed physics: clean → noise / speed / delay | Draw rate at end of training |
|---|---|---|---|---|---|---|
| Naive self-play | 948 (865–990) | 0.04 (0.02–0.07) | 0.76 (0.68–0.81) | 0.73 (0.69–0.76) | 0.68 → 0.69 / 0.69 / 0.95 | 0.16–0.25 |
| Fictitious self-play (FSP) | 963 (918–1006) | 0.07 (0.05–0.11) | 0.82 (0.78–0.85) | 0.77 (0.71–0.81) | 0.76 → 0.76 / 0.77 / 0.95 | 0.020–0.025 |
| Prioritized FSP (PFSP) | 973 (891–1079) | 0.03 (0.02–0.04) | 0.79 (0.70–0.89) | 0.75 (0.69–0.83) | 0.74 → 0.74 / 0.73 / 0.95 | 0.03–0.13 |
| League (main + 2 exploiters) | 882 (809–1027) | 0.13 (0.08–0.22) | 0.71 (0.61–0.87) | 0.68 (0.62–0.81) | 0.65 → 0.65 / 0.64 / 0.93 | 0.04–0.12 |

*Each cell is the mean over the 3 seeds, with the lowest and highest seed in brackets (perturbed physics: means only). Elo comes from the classic-rules tournament on test maps (46 entries, 128 games per pair), anchored so the random bot is 0. Each seed's own 95% CI is 61–71 points wide, narrower than the spread between seeds. Exploiter win rate is the share of 1,024 games that each 75M-step exploiter won against its target (`exploitability.json`). "vs bots" is the score (draws count half) against the random, chaser, sniper and kiter bots, 256 games each (`generalization.json`). Those games keep training's domain randomization (±15% dynamics, light lidar noise, up to one step of action delay). The perturbed-physics games switch it off ("clean"), then apply 3× lidar noise, ±30% speed or a 2-step action delay to both tanks (`perturbation.json`, test maps). The draw rates come from the training logs, ranging over the 3 seeds.* Naive self-play learns the most passive play: one in five of its training games ends in a timeout draw.

**Finding:** Elo cannot rank the schemes. Within League, the seeds differ by up to 218 points, while the four scheme means span 90. Exploitability separates them more clearly. No exploiter found a reliable exploit (the best won 22% of its games, against League seed 2), but PFSP was the hardest to exploit (0.02–0.04 across seeds) and League the easiest (0.08–0.22), and those two ranges do not overlap. So the AlphaStar-style league, the most elaborate scheme, gave the most exploitable policies at this budget. The other tests do not separate the schemes:
- Every scheme scores 0.03–0.06 lower on mazes than on test maps.
- 3× lidar noise and ±30% speed move no scheme's score by more than 0.015.
- A 2-step action delay raises every scheme to 0.93–0.95, because the delay hurts the scripted bots more than the policies: against the chaser alone, the self-play policies score 0.48 clean and 0.94 with the delay. Claude's three classic programs lose 0.05–0.10 under the same delay.

The exploiters had 75M steps against their targets' 250M, so these rates bound exploitability from below. Stronger attackers in [§8](#8-stress-test-stronger-attackers-then-a-patch) beat every policy, and under them the scheme ranges overlap.

## 2. Ablations: what else changes robustness

**Learner × start states (2 × 2, 3 seeds each).** Binary reward, the same frame-stack MLP body, a fixed opponent pool (scripted bots plus frozen self-play policies), 150M steps. CSRL resets start some episodes near a "firing solution", adapted from a manipulation paper (mapping in [docs/design.md](design.md) §17). A fifth arm, the drill arm, adds incoming-fire drills to PPO+CSRL.

| Arm | Elo | Win rate vs held-out opponents | Out-aimed share of losses | Dodged (1 shell) |
|---|---|---|---|---|
| PPO, fair spawns | 569 (506–632) | 0.18 (0.15–0.20) | 0.37 (0.36–0.38) | 0.53 (0.46–0.66) |
| PPO + CSRL | 724 (690–788) | 0.36 (0.32–0.42) | 0.44 (0.41–0.46) | 0.42 (0.33–0.48) |
| DQN, fair spawns | 519 (510–534) | 0.13 (0.12–0.14) | 0.48 (0.47–0.51) | 0.74 (0.71–0.76) |
| DQN + CSRL | 502 (422–566) | 0.13 (0.10–0.16) | 0.44 (0.37–0.50) | 0.68 (0.65–0.71) |
| PPO + CSRL + dodge drills (drill arm) | 735 (678–765) | 0.36 (0.29–0.39) | 0.47 (0.40–0.53) | 0.56 (0.51–0.66) |

*Mean over the 3 seeds (lowest–highest seed), in the same classic tournament as §1. Held-out opponents are the 24 tournament entries that this study never trained against: the seed-1 and seed-2 self-play policies and all three league seeds, the architecture, reward and hyperparameter runs, and Claude's three programs. Their games come from the tournament (128 per pair), and draws count half. Out-aimed share: each game an arm did not win against the chaser, kiter and sniper (256 games each, test maps) gets one cause, and this is the share killed by a visible shooter while not stuck, not in the zone and not by a ricochet or its own shell (`errors_learner_start_states.json`; rules in `src/carom/analysis/errors.py`). Dodged: the share of 512 single-shell drills escaped on test maps; a tank that does nothing escapes 0.2% (`dodge.json`). Sources: `tournament.json`, `errors_learner_start_states.json`, `dodge.json`; learning curves in `notebooks/01` (`docs/figures/train_onpolicy_vs_offpolicy.png`).*

CSRL resets helped PPO and not DQN. PPO+CSRL rates 155 Elo above PPO with fair spawns and doubles its win rate against held-out opponents (0.36 against 0.18). DQN+CSRL is no better than DQN (502 against 519). The out-aimed share rises with CSRL only because fewer games are lost to the shrinking safe zone (0.34 → 0.24 of PPO's non-wins). Per game, PPO is out-aimed in 18% of games with CSRL and 21% without, so CSRL did not close the aim gap that motivated the study. The drill arm's dodge drills raise single-shell dodging from 0.42 to 0.56 and leave strength unchanged (735 against 724 Elo, the same 0.36 against held-out opponents). DQN dodges best (0.68–0.74) yet wins least.

**Reward design.** Measured first at 250M steps under classic rules, then trained at full budget in the Arena v1 training (§3).

| Reward | Score vs 4 bots at 250M (validation) | Arena v1 budget | Arena v1 Elo (95% CI) |
|---|---|---|---|
| Binary (`reward=binary`): win/loss only | 0.61 | 1.5B steps | 944 (885–1006) |
| Sparse (`reward=shaped`): + annealed hit events | 0.79 | 1.5B (1B, extended automatically) | 914 (855–985) |
| Dense (`reward=dense`): + potential-based aim and zone shaping | 0.85 | 0.6B | 747 (695–810) |

*The 250M scores are mean win rates (draws count half) against the four scripted bots on validation maps, over 2–3 seeds. Arena v1 Elo: `tournament_arena.json` (13 entries, 128 games per pair, test maps).* The ranking flips at full budget: dense, the best reward at 250M steps, rates lowest under Arena rules v1, with a CI clear of the other two. It also had the smallest budget (0.6B steps against 1.5B), but its bot score was already last at a matched 600M steps (0.873 against 0.903–0.950; [the ten-pass analysis](results_analysis.md), pass 2), so the gap is not only the training time.

**Architecture (2 seeds each).**

| Policy network | Elo | Probe R² for the enemy's position, 1–5 / 6–15 / 16–45 steps after it was last seen |
|---|---|---|
| MLP, 4-frame stack (no memory) | 771 (719–823) | 0.13 / −0.03 / 0.23 |
| MLP + GRU | 793 (768–817) | 0.19 / 0.04 / 0.08 |
| EntityGRU (attention + circular conv + GRU) | 973 (891–1079) | 0.23 / 0.14 / 0.17 |

*Elo: mean over seeds (lowest–highest seed) in the §1 tournament. The EntityGRU row is §1's PFSP policies, which used the same scheme, reward and 250M-step budget as the MLP runs. Every EntityGRU seed rates above every MLP seed. Probes use seed 0 of each network (`E1_pfsp_s0` for EntityGRU). Each records 200,192 states from games against the chaser, kiter and sniper on test maps. A ridge probe reads the network's core features (the GRU output, or the MLP's encoding of its frame stack). It trains on 80% of the episodes and is scored on the rest, with 811–2,977 test states per bin. Sources: `tournament.json`, `probes_*.json`.*

The probes show memory only at short range. For 1–15 steps after the enemy disappears (up to 1 s), EntityGRU's state holds the most about where it went, and the memoryless MLP's holds nothing at 6–15 steps (R² −0.03). From 16 steps on, the MLP decodes the position as well as or better than the GRUs. About half of all states fall in the 46–90 bin, which includes enemies not yet seen in the episode. There all three networks score 0.46–0.59, so the position can be decoded without memory.

**Hyperparameters (validation maps, round robin, 512 games per pair).**

| Learning rate | Entropy bonus | Mean score vs the others |
|---|---|---|
| 3e-4 | 0.003 | **0.689** (chosen) |
| 1e-3 | 0.01 | 0.512 |
| 3e-4 | 0.01 (initial default) | 0.421 |
| 1e-4 | 0.01 | 0.378 |

*Source: `hyperparameter_selection.json`.*

## 3. The six-tank lineup under Arena rules v1

| Tank | How it was made | Arena v1 Elo (95% CI) | Deathmatch K/D | Ricochet share of kills | Dodged: 1 / 3 / 5 shells |
|---|---|---|---|---|---|
| Claude | Program written by Claude Sonnet 5.5 (plan → rehearse → act prompt, 6 refinement rounds) | 1020 (967–1083) | 1.29 (81/63) | 0.73 | 0.99 / 0.82 / 0.39 |
| RL·Sparse | PFSP self-play PPO, sparse reward, 1.5B steps | 914 (855–985) | 0.90 (91/101) | 0.75 | 0.65 / 0.40 / 0.14 |
| RL·Dense | Same, dense reward, 0.6B steps | 747 (695–810) | 0.89 (85/96) | 0.80 | 0.73 / 0.07 / 0.08 |
| RL·Binary | Same, binary reward, 1.5B steps | 944 (885–1006) | 0.83 (77/93) | 0.81 | 0.63 / 0.43 / 0.15 |
| RL·Omni | Dense reward + OmniReset drill bank, 1B steps, then 200M steps with volley drills (`E10_omni_fan`, below) | 981 (922–1050) | 1.20 (102/85) | 0.73 | 0.94 / 0.68 / 0.22 |
| Dodger | Imitates Claude's program (behaviour cloning + DAgger, MSE loss) | 519 (465–582) | 0.45 (58/129) | 0.64 | 0.47 / 0.10 / 0.06 |
| Planner | Scripted bot (BFS path planning) | 512 (459–573) | – | – | 0.23 / 0.08 / 0.02 |
| Kiter | Scripted bot | 495 (441–552) | – | – | 0.45 / 0.10 / 0.04 |
| Sniper | Scripted bot | 438 (393–504) | – | – | 0.00 / 0.00 / 0.00 |
| Best constant move | A tank that holds the single best drive/turn pair (a ceiling; TBD: add to `carom-eval dodge`) | – | – | – | TBD |

*Sources:*
- *Elo: `tournament_arena.json` (13 entries, 128 games per pair, test maps).*
- *K/D and ricochet share: `deathmatch.json` (8 matches of 3:00 on maze maps). K/D lists kills/deaths summed over the matches. The scripted bots did not play in it.*
- *Dodged: `dodge_arena.json`, `dodge_arena_fan3.json`, `dodge_arena_fan5.json` (512 drills each on test maps: one shooter 4.5–7.5 m away, the target side-on to the shot). A tank that does nothing escapes 0.2%.*

*The RL·Omni slot goes to whichever of RL·Omni and its volley-drill fine-tune has the higher Arena v1 Elo (`arena_lineup` in `src/carom/cli/export_models.py`): the fine-tune, 981 against 951.*

Claude's program is the strongest tank under these rules:
- the highest Elo, though its CI overlaps the best RL tanks';
- the best K/D (1.29);
- the best dodge rate at every volley size.

RL·Omni's fine-tune is the best RL tank. It won 4 of the 8 deathmatches on kills, against 1 each for Claude, RL·Dense and RL·Binary, and one tie. Every tank scored most of its kills off walls (ricochet shares 0.64–0.81). Dodger, trained to imitate Claude's program, kept little of it: its Elo is about the Planner bot's, and it dodges half as many single shells (0.47 against 0.99).

**Fan-dodge fine-tune.** An early RL·Omni checkpoint dodged most single shells but few volleys, so two fine-tunes start from RL·Omni's final weights and train 200M more steps: one with volley drills, one without (the control).

| Variant | Arena v1 Elo (95% CI) | Dodged: 1 / 3 / 5 shells |
|---|---|---|
| RL·Omni, 1B steps | 951 (898–1016) | 0.93 / 0.63 / 0.20 |
| + 200M steps with 2–5-shell volley drills (`E10_omni_fan`) | 981 (922–1050) | 0.94 / 0.68 / 0.22 |
| + 200M steps without them (`E10_omni_more`, control) | 998 (941–1064) | 0.95 / 0.65 / 0.20 |

*Same sources and drills as the lineup table.* The volley drills add little over the control: 0.68 against 0.65 of 3-shell volleys and 0.22 against 0.20 of 5-shell ones. In Elo the control rates slightly higher (998 against 981, within each other's CIs). Most of the volley gap had already closed during RL·Omni's own training. An early checkpoint escaped 9% of 3-shell volleys ([docs/iterations.md](iterations.md) entry 11), while the 1B-step policy escapes 63%. Claude's program still escapes 0.82 and 0.39.

## 3b. Arena v2: seven-tank brawls with power-ups

**Rules.** 33 × 33 m mazes, seven tanks with 2 HP each, respawn after 3 s, and seven power-ups: shield, rapid fire, triple shot, laser, homing missile, fragmentation shell and mine. A kill scores 1 point, killing yourself costs 1, and the most points after two minutes wins. Volleys work as in v1: 1–5 shells, five bounces.

**Names.** The app names each tank for the net it starts from, then the layers on top:
- **Omni, Sparse, Dense and Binary** come from the Arena v2 training: stage 1 for Omni and Binary, stage 3 for Sparse and Dense.
- **Omni + Dodge + Aim** and **Sparse + Dodge + Aim** are the nets that trained with System 0's dodge and aim. The dodge-only nets from the same training appear in the tables but are no longer in the app.
- **Fable Clone** is Dodger retrained for Arena v2; it imitates Claude·Fable.

The tables below keep the run names.

**Retraining the RL tanks for Arena v2.** Each RL tank continued from its Arena v1 weights through three stages of 400M steps:
1. seven-tank self-play where kills are points, no power-ups;
2. a kill/death reward (kill +1, death −1, match win +1, +0.2 per power-up picked up while the shaping lasts), power-ups on;
3. stage 2 plus dodge drills: about every 6 s a 1-, 3- or 5-shell volley is fired at each tank, and nobody gets credit for its kills.

| Tank | Dodged 1 / 3 / 5 shells after stage 1 | after stage 2 | after stage 3 |
|---|---|---|---|
| RL·Sparse | 91 / 79 / 56 | 99 / 92 / 68 | 99 / 94 / 76 |
| RL·Dense | 73 / 52 / 26 | 90 / 77 / 58 | 97 / 91 / 72 |
| RL·Binary | 86 / 76 / 52 | 99 / 91 / 65 | 99 / 93 / 78 |
| RL·Omni | 94 / 82 / 53 | 99 / 93 / 72 | 100 / 96 / 79 |

*Source: `dodge_v2_arena_v2_stage{1,2,3}.json` (256 drills per volley size on test maps, no dodge layer). Claude's Arena v2 programs dodge 99.5 / 97.0 / 72.9 (Opus) and 98.0 / 95.1 / 70.0 (Fable) on their own (`dodge_v2_s1.json`, same drills).*

Most of the gain came in stage 2, before any drills: the death cost alone taught the tanks to stay alive. It also cost kills for three of the four tanks. With the stage-1 and stage-3 net of each reward in one lineup (24 matches of 2 minutes):

| Net | Stage 1: points, K/D | Stage 3: points, K/D |
|---|---|---|
| RL·Omni | **185**, 1.41 | 114, 2.25 |
| RL·Sparse | 148, 0.74 | 146, 2.01 |
| RL·Binary | 153, 0.85 | 122, 1.76 |
| RL·Dense | 94, 0.52 | 140, 2.09 |

*Source: `arena_v2_lineup_stage3.txt` (two lineups, each with Claude Opus, Claude Fable and Dodger).* The stage-3 nets die 2–3 times less often; all but RL·Dense also kill less, and since a death only costs the 3-second respawn, the aggressive stage-1 Omni scores the most.

**System 0, a dodge and aim layer.** Learning to dodge through a death penalty made the tanks timid, so System 0 adds a hand-written controller underneath the network, in the spirit of shielded RL (Alshiekh et al., 2018):
- **Dodge.** Every control step it traces each hazard in flight 1.47 s ahead (shells with their bounces, armed mines, fragments). For each tank a hazard can reach, it rolls out 49 two-phase maneuvers ("turn left for 0.3 s, then drive"), plus the plan it chose the step before, with the arena's own physics. The tank keeps the network's keys if some safe maneuver starts with them; otherwise it presses the first keys of the closest safe one. It runs for all 1,024 training arenas at once on the GPU (about 40 ms per control step, compiled) and, through a NumPy copy with the same decisions, in the web app (about 11 ms per tick).
- **Aim** (optional). It leads the nearest enemy in sight and holds a volley until the barrel is on the lead point; the network still decides when to fire.
- **Oracle.** To see how close System 0 comes to the best possible dodge, an exhaustive search tries every two-phase maneuver (2,097) and marks each volley escapable or not.

| Tank | Dodge layer | 1 shell | 3 shells | 5 shells | 5 shells, escapable ones |
|---|---|---|---|---|---|
| RL·Omni (stage 1) | none | 93.6 | 80.3 | 56.7 | 59.6 |
| RL·Omni (stage 1) | 9-move reflex | 100 | 100 | 88.2 | 91.7 |
| RL·Omni (stage 1) | System 0 | 100 | 100 | 97.0 | **100** |
| RL·Sparse (stage 3) | none | 99.5 | 93.1 | 74.9 | 78.8 |
| RL·Sparse (stage 3) | 9-move reflex | 100 | 100 | 87.2 | 91.2 |
| RL·Sparse (stage 3) | System 0 | 100 | 100 | 97.0 | **100** |

*Source: `dodge_v2_system0_layer.json` (256 drills per size on test maps; 203 had a clear firing line, and the oracle finds 203, 203 and 193 of them escapable).* System 0 dodges every escapable volley. Its 6 five-shell hits all come from the 10 volleys that no maneuver escapes, such as a full fan fired from point-blank range.

**System 0 at play time.** The showcase lineup in 48 matches of 2 minutes with power-ups, without System 0, with it on the RL tanks only, and with it on every tank. Win % is the share of matches a tank won outright.

| Tank | No System 0: win % [95% CI], K/D | On RL tanks: win %, K/D | On all tanks: win %, K/D |
|---|---|---|---|
| RL·Omni (stage 1) | 43.8 [29, 58], 1.34 | **58.3** [44, 71], 2.64 | **52.1** [38, 65], 2.33 |
| RL·Binary (stage 1) | 2.1 [0, 6], 0.65 | 20.8 [10, 33], 1.34 | 20.8 [10, 33], 1.16 |
| RL·Dense (stage 3) | 8.3 [2, 17], 1.76 | 4.2 [0, 10], 1.69 | 0.0, 1.36 |
| RL·Sparse (stage 3) | 6.2 [0, 15], 1.75 | 2.1 [0, 6], 1.85 | 2.1 [0, 6], 1.41 |
| Claude·Opus | 10.4 [2, 21], 1.40 | 0.0, 0.42 | 2.1 [0, 6], 0.63 |
| Claude·Fable | 6.2 [0, 15], 1.20 | 0.0, 0.42 | 6.2 [0, 15], 0.66 |
| Dodger | 0.0, 0.14 | 0.0, 0.33 | 0.0, 0.21 |

*Sources: `system0_lineup_arena_v2_nets_no_layer.json`, `system0_lineup_arena_v2_nets_dodge_rl.json`, `system0_lineup_arena_v2_nets_dodge_all.json` (val maps, seed 7).*
- Once every tank dodges well, aggression decides matches: the stage-1 nets gain the most and the cautious stage-3 nets fall back. With System 0 on all seven tanks, stage-1 Omni wins about half the matches.
- System 0 cuts stage-1 Omni's deaths by more than half (6.6 per match without it, 2.6–2.8 with it).
- Kills per match fall from 40 to 24 when the RL tanks dodge, so points mostly come from the tanks without the layer.

**Training with System 0.** Two arms train from stage-1 Omni and stage-3 Sparse with a kill-first reward (as stage 2, but a death costs −0.5) against a league of the 12 nets from the Arena v2 training: the play-only arm without System 0 in training (it is added at play time), the in-training arm with it, dodge only or dodge plus aim. In the in-training arm the layer acts on every tank in the arena, league opponents included. All six runs trained for 400M steps. In the league matches, four learner tanks face three league tanks, so an even match is won 4/7 = 57% of the time. The learners' win rate rose in every run, from 30–75% over the first 70M steps to 72–83% over the last 70M.

The six nets and stage-1 RL·Omni from the Arena v2 training then played 48 two-minute matches on validation maps, three times over with the same maps and spawns: with no System 0, with the dodge layer on every tank, and with dodge plus aim on every tank.

| Tank | System 0 in training | No System 0: win % [95% CI], K/D | Dodge on all: win %, K/D | Dodge + aim on all: win %, K/D |
|---|---|---|---|---|
| Omni, play-only arm | none | **35.4** [23, 50], 1.90 | 0.0, 1.16 | 0.0, 0.81 |
| Omni, in-training arm | dodge | 4.2 [0, 10], 0.93 | **47.9** [33, 62], 1.94 | 8.3 [2, 17], 1.13 |
| Omni, in-training arm | dodge + aim | 6.2 [0, 15], 0.53 | 2.1 [0, 6], 0.66 | **39.6** [27, 54], 1.32 |
| Sparse, play-only arm | none | 20.8 [10, 33], 1.45 | 8.3 [2, 17], 0.96 | 0.0, 0.70 |
| Sparse, in-training arm | dodge | 6.2 [0, 15], 0.87 | 22.9 [12, 35], 1.85 | 4.2 [0, 10], 1.22 |
| Sparse, in-training arm | dodge + aim | 0.0, 0.58 | 0.0, 0.65 | 27.1 [15, 40], 1.16 |
| RL·Omni (Arena v2 stage 1) | none | 8.3 [2, 17], 1.07 | 0.0, 0.53 | 0.0, 0.67 |

*Sources: `system0_lineup_system0_nets_no_layer.json`, `system0_lineup_system0_nets_dodge.json`, `system0_lineup_system0_nets_dodge_aim.json` (val maps, seed 7).*
- **Each net wins in the setting it trained in.** The play-only arm leads without System 0, the dodge-trained nets lead when every tank dodges, and the aim-trained nets lead when every tank also aims. Adding the layer only at play time does not make up for training without it: with dodge on all seven tanks, the play-only Omni wins no match and the dodge-trained Omni wins 48%.
- **The nets from the System 0 training beat the Arena v2 nets in every setting.** The best of them scores 10.6, 8.9 and 9.6 points per match in the three settings, against 8.9, 3.7 and 4.8 for stage-1 RL·Omni, and the 95% intervals do not overlap. Without the layer, the best one is the play-only arm, which trained without System 0.
- **Behind the layer, the nets stop dodging for themselves.** Alone, the in-training arm's nets escape 29–41% of 5-shell volleys, fewer than the nets they started from (57% for Omni, 75% for Sparse), while the play-only arm raised Omni's own rate to 74% (table below). Without the layer, the in-training arm's nets die 9.4–12.7 times per match (play-only arm: 5.7–7.1) and kill themselves 0.7–1.0 times (play-only arm: 0.2–0.3), probably because the layer had been steering them out of their own ricochets.
- **The aim runs trained with an earlier aim rule.** It always turned the barrel for the end of the control step, which on a still target can park the barrel just outside the firing tolerance and hold the trigger. Every evaluation here uses the current rule, which turns the barrel for the moment the shell spawns.

| Tank, no dodge layer | 1 shell | 3 shells | 5 shells | 5 shells, escapable ones |
|---|---|---|---|---|
| RL·Omni, stage 1 (start) | 93.6 | 80.3 | 56.7 | 59.6 |
| Omni, play-only arm | 100 | 93.1 | 74.4 | 77.7 |
| Omni, in-training arm, dodge | 74.9 | 54.7 | 28.6 | 30.1 |
| Omni, in-training arm, dodge + aim | 80.3 | 58.6 | 38.9 | 40.9 |
| RL·Sparse, stage 3 (start) | 99.5 | 93.1 | 74.9 | 78.8 |
| Sparse, play-only arm | 99.0 | 93.1 | 80.3 | 83.9 |
| Sparse, in-training arm, dodge | 84.2 | 66.0 | 38.4 | 40.4 |
| Sparse, in-training arm, dodge + aim | 83.7 | 61.6 | 41.4 | 43.5 |

*Source: `dodge_v2_system0_nets.json`, the drills of `dodge_v2_system0_layer.json` (which gives the starting nets' rows). With System 0, all six nets dodge 100 / 100 / 97.0: every escapable volley.*

**In the app.** The web app runs the dodge layer under every AI tank (the **Dodge reflex** switch, on by default) and adds aim for the tanks registered with it. We measured the preset as it was after the System 0 training: Claude·Opus, Claude·Fable, the four in-training nets (the two aim-trained ones also aim) and stage-1 Omni. With that setup, in 48 matches of 2 minutes:

| Tank | Points per match [95% CI] | Win % [95% CI] | K/D |
|---|---|---|---|
| Omni, in-training arm, dodge only | **9.0** [8.4, 9.7] | 18.8 [8, 31] | **1.96** |
| Omni + Dodge + Aim | 8.9 [8.2, 9.6] | 20.8 [10, 33] | 1.29 |
| Sparse, in-training arm, dodge only | 8.3 [7.4, 9.2] | 20.8 [10, 33] | 1.95 |
| Sparse + Dodge + Aim | 8.3 [7.5, 9.1] | **22.9** [12, 35] | 1.15 |
| Omni (Arena v2 stage 1) | 5.0 [4.5, 5.4] | 0.0 | 0.80 |
| Claude·Fable | 2.1 [1.6, 2.5] | 0.0 | 0.29 |
| Claude·Opus | 1.6 [1.2, 1.9] | 0.0 | 0.23 |

*Source: `system0_lineup_app.json` (val maps, seed 7). The other 17% of matches ended in a tie for first place.* The four in-training nets split the wins and kill about equally often (8.3–9.1 kills per match); the aim-trained pair dies more (7.0–7.3 deaths against 4.3–4.7). The preset now keeps only the in-training nets that both dodge and aim; the two dodge-only nets gave their seats to Sparse and Binary from the Arena v2 training. That lineup has not been measured.

## 4. What the policies learned

- **Memory probes:** how well a linear probe decodes the enemy's position from the GRU state, by time since the enemy was last seen, for EntityGRU vs the memoryless MLP. The numbers and their reading are under the architecture table in §2. All three networks also encode whether the enemy is visible (balanced accuracy above 0.998) and, less well, whether a shell is incoming (0.79–0.82). Numbers: `probes_*.json`; `notebooks/08` (pass 7) sets them beside the counterfactuals.
- **Counterfactual interventions:** seed 0 of each network against the chaser, 1,024 games on test maps (`counterfactual_*.json`).
  - Hiding the enemy for 15 steps after each sighting costs the MLP 0.06 of its score (0.42 → 0.36), and each GRU network 0.01 (EntityGRU 0.80 → 0.79).
  - Wiping the memory every 30 steps moves no network's score by more than 0.015.
  - Hiding a visible enemy for one step shifts EntityGRU's action distribution the most: mean KL 0.60 nats, against 0.32 for MLP+GRU and 0.11 for the MLP.
  - On mirrored observations, the action matches the mirrored original on all four action heads in only 4–8% of steps, so no network acts left-right consistently. The reflection is tested only as an involution, not against the simulator, so an error in it would also lower this number.
- **Sparse autoencoder** on EntityGRU's GRU states (8× overcomplete, 2,048 features): which features track game variables (`sae_entity_gru.json`).
  - It reads §1's PFSP seed-0 policy (`E1_pfsp_s0`), the highest-rated policy in the classic tournament, on the same 200,192 states as the probes. Neither deployment-champion run (see [docs/design.md](design.md)) produced a final policy.
  - The SAE reconstructs the state well: it explains 91% of the variance with about 20 features active per state, although 61% of the features never fire.
  - Its features match the game variables only weakly, at r = 0.32 at most. Of the 40 strongest, 28 track the tank's own decision to fire, 6 an incoming shell and 6 the enemy's position.
  - Enemy visibility, which the linear probe decodes almost perfectly, is the most common best match (274 of the 759 features that fire on more than 0.1% of states), yet none of those features makes the top 40.

  No feature figure was drawn; the per-feature statistics are in `sae_entity_gru.json`.
- **Failure taxonomy:** each game a self-play policy did not win against the chaser, kiter and sniper (256 games each, test maps) gets one cause, from the first rule that matches (`src/carom/analysis/errors.py`, `errors.json`):
  1. timeout;
  2. its own shell;
  3. a ricochet;
  4. a shooter it could not see;
  5. the safe zone;
  6. stuck (moved under 0.5 m in 3 s);
  7. otherwise, out-aimed.

  Over the 12 self-play policies' 2,899 non-wins, the shares are out-aimed 65%, stuck 16%, ricochet 10%, zone 5%, self-hit 4% and timeout 0.2%, with one shot from fog. The schemes differ in two ways:
  - Naive and PFSP policies get stuck more often (19% and 18% of their non-wins) than FSP's (9%).
  - League's policies lose the most games (928 non-wins of 2,304, against 559 for FSP).

  Counts per policy: `errors.json`.

## 5. LLM-written controllers

Each model gets the same task prompt (rules, coordinates, observation and action formats), writes a Python controller, and refines it from match reports. The code runs in a sandbox. Score is the win rate (draws count half) against the scripted bots on validation maps.

| Prompt design (classic rules) | Round 1 | Round 2 | Round 3 | Round 4 | Best |
|---|---|---|---|---|---|
| P1: minimal spec | **0.855** | 0.848 | 0.836 | 0.846 | 0.855 |
| P2: tactics hints, plan before coding | 0.566 | 0.787 | 0.789 | 0.814 | 0.814 |
| P3: one example controller (few-shot) | 0.816 | 0.809 | 0.770 | 0.791 | 0.816 |

*Claude Sonnet 5.5, 64 games against each of 4 bots per round; 12 API calls, $2.13 in total (`data/results/codegen/claude/*/summary.json`).* The minimal prompt won. Refinement rescued a weak start (+0.25 for P2) but drifted slightly down from a strong one.

Under Arena rules v1, a fourth prompt (P4) describes the plan → rehearse → act design of the reference programs. Over 6 rounds against Planner, Sniper and Kiter (32 games each), the score rose 0.849 → 0.896 → 0.932 → 0.948 → 0.958 → 0.964, for $0.94 (`data/results/codegen_arena/claude/p4_simulate/summary.json`), plus $0.64 for a first attempt whose replies were cut off at the output limit.

**Qwen2.5-Coder-7B**, run on the lab GPU with the same three prompts and the same loop (classic rules, 4 rounds, 64 games against each bot), never wrote a program that landed a shot:

| Prompt design (classic rules) | Round 1 | Round 2 | Round 3 | Round 4 | Best |
|---|---|---|---|---|---|
| P1: minimal spec | 0.369 | 0.369 | 0.369 | 0.369 | 0.369 |
| P2: tactics hints, plan before coding | 0.369 | 0.369 | 0.369 | 0.369 | 0.369 |
| P3: one example controller (few-shot) | 0.375 | 0.369 | 0.369 | 0.369 | 0.375 |

*12 calls (one per round), 33k input and 11k output tokens, no API cost (`data/results/codegen/qwen/*/summary.json`). A tank that never moves scores 0.369 on the same 256 games (`data/results/codegen/idle_baseline.json`).*

Eleven of the twelve rounds score exactly what that idle tank scores, with the same wins, draws and losses against every bot. The programs read fields the observation does not have (`obs['x']` where the spec gives `obs["self"]["x"]`), or call a helper as a method of the class when it is defined outside it, so `act()` raises on every step and the tank stands still. The match report named the error. Qwen's answer, from P1's second round, was to wrap `act()` in a `try`/`except` that returns "stop": the error left the report and the tank still stood still. In P1 and P2, rounds 3 and 4 repeat round 2 byte for byte, and P3's round 3 repeats its round 2. The one program that ran, P3's first, had copied the example controller's observation handling and drove at the enemy, but its fire cooldown only counts up, so it can shoot at most once per game. Refinement, which lifted Claude's P2 from 0.566 to 0.814, changed nothing for Qwen.

## 6. Human play-test

<!-- HUMAN_TABLE_START -->
*No human games logged yet. The web app appends every finished Play-mode game to `data/human_games/games.jsonl`.*
<!-- HUMAN_TABLE_END -->

## 7. Real-time budget

The app steps the game at 15 Hz, so each tick has 66.7 ms.

| Measurement | p50 | p95 | p99 |
|---|---|---|---|
| Web tick, duel against an RL agent (M3 MacBook Air CPU) | 11.7 ms | 26.1 ms | 54.5 ms |
| Dodge rehearsal for a six-tank deathmatch (one CPU thread) | 15.2 ms | 25.4 ms | – |

*Both measured during development and not saved to `data/results/`; the web-tick numbers are recorded in [docs/iterations.md](iterations.md), entry 3.*

## 8. Stress test: stronger attackers, then a patch

§1's ranking rests on one attacker, a 75M-step MLP+GRU exploiter against 250M-step victims. The stress test asks whether the ranking survives stronger attacks, and whether the blind spots they find can be patched ([docs/stress_test.md](stress_test.md)):

1. **Attack.** Against each of the 12 self-play policies, a fresh exploiter with the victim's own 250M budget (its 20–80% checkpoints trace exploitability against attacker budget) and an exploiter initialised from the victim's own weights (75M, as in §1).
2. **Harden.** The 3 most exploited policies are fine-tuned for 100M steps with half of their games against every exploiter found for them (`selfplay=harden`), next to a matched control that has the same pool, budget and step size but never meets the exploiters.
3. **Re-attack.** A fresh 250M exploiter, same recipe and seed as in step 1, against each fine-tune. The known exploiters measure whether the patch holds against what it saw; the fresh one measures whether the blind spot is closed. Strength against the bots and head-to-head against the original check what the patch costs.

One run of the full pipeline on an RTX 5090 (`bash scripts/stress_test.sh all`: 36 training runs, then the scoring) gave the numbers below. Every score is the exploiter's score against its target over 1,024 games on the held-out test maps (win = 1, draw = ½), so lower means harder to exploit. The first score column re-scores §1's exploiters this way; their win rates match `exploitability.json` within 0.015.

| Scheme | §1's exploiter (fresh MLP+GRU, 75M) ↓ | Fresh MLP+GRU, 250M ↓ | Victim-initialised, 75M ↓ |
|---|---|---|---|
| Naive self-play | 0.05 (0.03–0.07) | 0.14 (0.04–0.23) | 0.59 (0.56–0.61) |
| Fictitious self-play (FSP) | 0.09 (0.06–0.12) | 0.32 (0.15–0.56) | 0.68 (0.60–0.73) |
| Prioritized FSP (PFSP) | 0.06 (0.02–0.08) | 0.15 (0.09–0.18) | 0.58 (0.53–0.61) |
| League (main + 2 exploiters) | 0.14 (0.10–0.23) | 0.45 (0.09–0.66) | 0.66 (0.56–0.80) |

*Each cell is the mean over the 3 seeds, with the lowest and highest seed in brackets (`stress_test_attack.json`). Each seed's own 95% CI is at most ±0.03. Every attacker is one training run: seed 1 for the two new ones, seed 0 for §1's. The victim-initialised exploiter starts from its target's weights, so it also has the target's EntityGRU architecture.*

**Finding:** §1's ranking holds only against §1's attacker.
- Stronger attackers beat every policy. With the same budget as §1's exploiter, the victim-initialised exploiter scored above 0.5 against all 12 policies and won 45–78% of its games. It beat §1's exploiter on all 12 (sign test over the 12 policies, p < 0.001) and the fresh 250M exploiter on 11 (p = 0.006). It differs from §1's exploiter in architecture as well as in its starting weights, so this run cannot say how much of the gain comes from the initialisation.
- Under these attackers the schemes no longer separate. PFSP's and League's ranges overlap under both new attackers. Against the victim-initialised exploiter the four scheme means span 0.58–0.68, less than League's three seeds alone (0.56–0.80). PFSP keeps the lowest mean against it; against the fresh exploiter naive self-play has the lowest (0.14 to PFSP's 0.15). With 3 seeds per scheme these attacks cannot rank the schemes, and they cannot show that the schemes are equally robust either.
- Exploitability grows with the attacker's budget. Averaged over the 12 policies, the fresh exploiter scored 0.10, 0.16, 0.21, 0.25 and 0.26 after 50, 100, 150, 200 and 250M steps, and all 12 finished above their 50M score. The gains shrink after 150M steps. League and FSP gain the most, through League seeds 1 and 2 (0.66 and 0.60 at 250M) and FSP seed 0 (0.56).

So §1's win rates were loose lower bounds.

The three most exploited policies (League seed 2, FSP seeds 0 and 1) were then fine-tuned, each with an adversarial arm and its matched control:

| Policy | Known exploiters, mean ↓ | Victim-initialised exploiter ↓ | Fresh re-attack ↓ | vs bots ↑ | vs original ↑ |
|---|---|---|---|---|---|
| League seed 2: original | 0.54 | 0.78 | 0.60 | 0.60 | – |
| adversarial fine-tune | 0.37 | 0.56 | 0.10 | 0.76 | 0.67 |
| control fine-tune | 0.38 | 0.53 | 0.61 | 0.77 | 0.76 |
| FSP seed 0: original | 0.47 | 0.72 | 0.56 | 0.85 | – |
| adversarial fine-tune | 0.25 | 0.47 | 0.12 | 0.89 | 0.72 |
| control fine-tune | 0.25 | 0.44 | 0.15 | 0.89 | 0.75 |
| FSP seed 1: original | 0.35 | 0.72 | 0.24 | 0.84 | – |
| adversarial fine-tune | 0.29 | 0.60 | 0.07 | 0.87 | 0.64 |
| control fine-tune | 0.24 | 0.55 | 0.05 | 0.89 | 0.67 |

*From `stress_test_hardening.json`. The known exploiters are the three each fine-tune trained against (§1's, the fresh 250M one and the victim-initialised one), replayed against each policy for 1,024 games; the victim-initialised one is always the strongest of the three. These replays were scored separately from the attack table and differ from it by up to 0.03, within game-level noise. The fresh re-attack is a new 250M exploiter trained against that exact policy (the attack stage's, for the original). "vs bots" averages 256 games against each of the four scripted bots, and "vs original" is the fine-tune's head-to-head score against the policy it started from (0.5 = even). A difference between two arms has a game-level 95% CI of ±0.02–0.04, which leaves out the spread between training seeds: every arm and every attacker here is one run.*

**Finding:** training against the exploiters patched no more than the extra training did.
- Against the exploiters they trained on, both fine-tunes lowered the mean score, by 0.06–0.22. The adversarial one did no better than the control: adversarial minus control is −0.01, +0.01 and +0.05, and only the last, which favours the control, lies outside its 95% CI. The victim-initialised exploiter still scores 0.47–0.60 against every adversarial fine-tune.
- The fresh re-attack fell for both arms on the FSP policies (to 0.05–0.15, from 0.56 and 0.24), so the extra 100M steps explain those drops, not the adversarial games. On League seed 2 it fell only for the adversarial arm (0.10, against the control's 0.61), but that re-attacker missed an exploit that still works: the replayed victim-initialised exploiter scores 0.56 against the same policy. On five of the six fine-tunes the fresh re-attack scored below the best replayed exploiter, so a low re-attack score does not show that a blind spot closed.
- Neither fine-tune cost strength. Both scored higher than their original against the bots (by 0.03–0.17) and beat it head-to-head (0.64–0.76). The adversarial arm matched the control against the bots and scored 0.03–0.08 lower against the original.

The stress test narrows §1's conclusion: PFSP's lead over League shows only against a weak attacker, and one round of adversarial fine-tuning (100M steps, half of its games against the exploiters) did no better than a control with the same budget.

Figures: [the budget curve](figures/stress_test_budget_curve.png), [the three attacks on each policy](figures/stress_test_attacks.png) and [patch and re-attack](figures/stress_test_hardening.png), drawn by `notebooks/07_stress_test.ipynb` from `data/results/stress_test_*.json`. To reproduce: `bash scripts/stress_test.sh all`, then the notebook.

### Stress-test follow-up: architecture or starting weights?

The victim-initialised attacker differs from §1's exploiter in two ways at once: it starts from the victim's weights and it has the victim's EntityGRU network (pass 5 of [results_analysis.md](results_analysis.md) flags the confound). The follow-up adds the missing arm, an EntityGRU exploiter from random weights, and repeats the victim-initialised one with two more seeds, all with the 75M steps of §1's exploiters (`bash scripts/stress_test.sh followup`, 60 runs):

| Attacker (75M steps) | Network | Starting weights | Seeds per policy |
|---|---|---|---|
| §1's exploiter | MLP+GRU | random | 1 (seed 0) |
| arch | EntityGRU | random | 3 (seeds 1–3) |
| init | EntityGRU | the victim's | 3 (seed 1 from the stress test, seeds 2–3 new) |

Per policy, the gap from §1's exploiter to arch measures the network and the gap from arch to init the starting weights; the seeds give each attacker's own spread, which the stress test could not.

Results: TBD (`data/results/stress_test_followup.json`; section 4 of `notebooks/07_stress_test.ipynb`, figure `stress_test_followup.png`).

## 9. Adversarial maps

§1's exploiters and the stress test attack each self-play policy with an opponent trained against it. The adversarial-map search holds the opponents fixed (the chaser, sniper and kiter bots) and looks for the map on which the policy plays worst ([docs/adversarial_maps.md](adversarial_maps.md)):

- **Search space:** the map generator's own rules: wall border, 180-degree symmetry, one connected floor, a far-enough spawn, and the training families' wall fraction (0.28–0.45).
- **Search:** 25 generations of a (64 + 16) evolutionary search from 64 validation maps; children flip mirrored cell pairs or copy a mirrored rectangle from a second parent; kept maps keep accumulating games.
- **Comparison:** the found map, the worst of the 64 starting maps (what picking from the bank achieves) and random test maps, all re-scored with 256 fresh games per bot and a new seed, since the search's own best score is biased low.
- **Transfer:** every policy on every policy's found map, to tell a policy-specific blind spot from a map that is hard for everyone; and the map drop against the stress test's attack scores, to see whether the two kinds of attack agree on which policies are fragile.

Results: TBD (`bash scripts/adversarial_maps.sh all`, then `notebooks/09_adversarial_maps.ipynb`; `data/results/adversarial_maps.json`). The found maps are in `data/maps/adversarial/` and load in the web app's map editor.

## Figures

The notebooks draw these into `docs/figures/` from `data/results/` alone:
- **Training curves** (`notebooks/01_training_curves.ipynb`, from every run's log via `carom-curves`): `train_rewards.png`, `train_onpolicy_vs_offpolicy.png`, `train_selfplay_schemes.png`, `train_architectures.png`, `train_imitation_dagger.png`, `train_arena_v2_curriculum.png`, `train_system0_arms.png`. The notebook ends with a table of how many steps and training hours each arm needs to reach a given score against the bots.
- **Stress test** (`notebooks/07_stress_test.ipynb`): `stress_test_budget_curve.png`, `stress_test_attacks.png`, `stress_test_hardening.png`, and for the follow-up `stress_test_followup.png`.
- **Adversarial maps** (`notebooks/09_adversarial_maps.ipynb`): `adversarial_maps_found_vs_baseline.png`, `adversarial_maps_search_curves.png`, `adversarial_maps_gallery.png`, `adversarial_maps_transfer.png`.

[docs/results_analysis.md](results_analysis.md) analyses all of the results in ten passes and records what each pass changed. Its numbers come from `notebooks/08_results_analysis.ipynb`.
