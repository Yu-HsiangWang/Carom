# What the results say: ten passes over the Carom experiments

*Analysis report, 2026-12-02, revised after a review by a reader outside the project. Every
number comes from `data/results/` through
[`notebooks/08_results_analysis.ipynb`](../notebooks/08_results_analysis.ipynb) (one cell per pass)
and [`notebooks/01_training_curves.ipynb`](../notebooks/01_training_curves.ipynb) (training curves,
figures in `docs/figures/train_*.png`). Written to the lab writing protocol: a terminology list
first, the argument outlined before the prose, and one key idea.*

## Abstract

Controllers learned by self-play can look strong in a tournament and still lose to an opponent
trained to find one blind spot, as superhuman Go programs did (Wang et al., 2023). Which training
choices reduce that exploitability is hard to answer: exploitability can only be estimated with an
attacker of limited strength, and few studies vary the training pipeline while measuring it. We
trained recurrent PPO policies for a two-tank duel and a seven-tank arena. We varied the opponent
sampling scheme, the network, the reward, the start-state distribution and the learner, and
measured each policy's strength (Elo and the score against scripted bots) and its exploitability
(the score of an attacker trained against it). Ten successive analysis passes over 78 training logs
and the evaluation files show that strength and exploitability have to be measured separately. The
cheap bot score orders policies like the tournament does (Spearman ρ = 0.90 over 39 runs), but
neither shows a clear relation to exploitability (|ρ| ≤ 0.33 against the weakest attacker, n = 12).
The training choices whose effect holds for every seed are the network structure, the on-policy
learner and the start-state distribution. The opponent sampling scheme mainly changes how often a
policy settles into draws, and its exploitability ranking holds only against the weakest attacker.
Policies trained with the hand-written System 0 layer score most in the System 0 setting they
trained in and escape far fewer volleys without it. This argues for training and evaluating a
controller with the exact stack it will be deployed with.

## Terminology

One term per concept, used the same way in the text, the figures and the tables.

| Preferred term | Meaning and scope in this report | Source | Avoid |
|---|---|---|---|
| policy | A trained network that maps observations to the four action heads (drive, turn, turret, fire). An Arena v2 tank that uses System 0 is a policy plus the layer | — | agent, model, bot (for a network) |
| scripted bot | One of the four hand-written opponents: random, chaser, sniper, kiter | `agents/scripted.py` | baseline |
| bot score | Mean over the four scripted bots of (wins + ½ draws) / games: 128 games per bot on validation maps, logged every 50 training iterations, or on test maps where stated | `rl/monitor.py`, `generalization.json` | win rate (draws count half) |
| Elo | Bradley–Terry rating from a round-robin tournament, random bot anchored at 0, bootstrap 95% CI | `eval/bradley_terry.py` | skill |
| attacker | A policy trained only to beat one frozen victim, used to measure exploitability. Three kinds: the exploiter test's fresh attacker (new weights, 75M steps; "the weak attacker"), the stress test's fresh attacker (250M steps) and the stress test's victim-initialised attacker (75M steps from the victim's own weights) | Gleave et al., 2020 | adversary; "exploiter" except where it names a file, the exploiter test or the league's training roles |
| exploitability | An attacker's score against its victim over 1,024 games on test maps; pass 4 uses the weak attacker's win rate instead, as stated there. A lower bound: a stronger attacker can only find more | Exploiter test, stress test | robustness |
| opponent sampling scheme | How the learner's training opponents are drawn: naive (latest self), FSP (uniform over past snapshots), PFSP (weighted toward the opponents it beats least), league (a main agent plus exploiters that train against it) | Heinrich et al., 2015; Vinyals et al., 2019 | self-play variant |
| start-state distribution | Where training episodes begin: fair spawns; CSRL resets, which start episodes near a firing solution; or the OmniReset drill bank, which starts them inside practice situations such as an incoming volley | Toussaint et al., 2026; Yin et al., 2026 | curriculum (kept for the Arena v2 stages) |
| on-policy / off-policy | PPO updates only on rollouts the current policy just collected; DQN learns from a replay buffer filled by earlier policies | Schulman et al., 2017; Mnih et al., 2015 | — |
| binary / shaped / dense reward | Win/loss only; plus ±0.2 per hit, annealed to zero halfway through training; plus potential-based aim and zone terms | Ng et al., 1999 | "sparse" for shaped: the evaluation tables use it, and an older config named the binary reward `sparse` |
| imitation, behaviour cloning, DAgger | Training a policy on a teacher's actions; DAgger adds rounds where the student drives and the teacher labels | Ross et al., 2011 | distillation |
| agreement | Share of states where the student's most likely action equals the teacher's on all four heads | `rl/imitation.py:198` | accuracy |
| System 0 | The hand-written layer under an Arena v2 policy: a dodge layer (49 two-phase maneuvers rolled out against every hazard in flight), optionally with an aim layer | `docs/evaluation.md` §3b | "planning layer", "safety layer", "shield", "reflex" (the older 9-move layer) |
| adaptation to System 0 | A policy's behaviour and strength depending on the System 0 setting it trained with. The layer itself is fixed | — | co-adaptation (implies both sides adapt), overfitting |
| stuck share | Share of a policy's non-wins against the scripted bots that ended stuck (moved under 0.5 m in 3 s) | `analysis/errors.py` | — |
| points per match | Kills minus self-kills in one two-minute Arena v2 match | `docs/evaluation.md` §3b | score (kept for duels) |
| arm / seed | One training configuration / one independent run of it | — | — |

**Experiments and rule sets.**
- *Classic rules:* duels of two tanks, one shell at a time, one ricochet, fog of war.
- *Arena rules v1:* duels with volleys of 1–5 shells, five ricochets and full information.
- *Arena v2:* seven-tank matches with power-ups and respawns.

| Experiment | What it varied | Rules |
|---|---|---|
| Self-play scheme comparison | Opponent sampling scheme, 3 seeds each | classic |
| Architecture comparison | Network | classic |
| Reward comparison | Reward at 250M steps | classic |
| Hyperparameter sweep | Hyperparameters | classic |
| Exploiter test | Attackers against the 12 self-play policies | classic |
| Learner and start-state study | PPO vs DQN × start states | classic |
| Arena v1 training | The showcase tanks at full budget; "RL·Binary" is its binary-reward tank | Arena v1 |
| Dodger imitation | Imitation (Dodger) | Arena v1 |
| Arena v2 training | A three-stage curriculum | Arena v2 |
| Stress test | Stronger attackers and an adversarial fine-tune of three self-play policies | classic |
| System 0 training | Training with System 0; the "Omni" policies start from the Arena v2 Omni tank (dense reward + OmniReset) | Arena v2 |

## Argument outline

1. **Central argument.** Strength and exploitability have to be measured separately. The training
   choices that reliably change outcomes are the network, the learner and the start states, not
   the opponent sampling scheme.
2. **Measurement:** passes 1, 4, 5 and 6 test what each measure can be trusted for.
3. **Training choices:** passes 2, 3, 7 and 8 test one each: reward, learner, network, imitation.
4. **Arena v2:** pass 9 extends the argument to the hybrid controllers.
5. **Audit:** pass 10 checks seven headline claims seed by seed and states what survives.

## How the passes were supervised

Each pass had to do five things:
- pose one falsifiable question;
- compute the answer from the result files only;
- state the insight;
- attack it with a confound, a small n or a measurement artefact;
- carry forward only what survived.

Where a pass contradicted an earlier belief, the report says so. With 12 or fewer units per
comparison, correlations and effect sizes describe the data. None of the scheme comparisons reaches
p < 0.05, and we make no significance claims for them. Pass 10 applies one strict test to seven
headline claims: does every seed of one arm beat every seed of the other? Finally, a reader outside
the project checked every number and flagged overstatements (last section).

---

## Pass 1. Does the cheap training metric rank policies like the tournament?

**Belief before.** The bot score saturates for strong policies, so it should stop ordering them
once they beat the bots most of the time.

**Evidence.**
- *All classic-rules runs:* across 39 runs (the self-play scheme, architecture and reward
  comparisons, the hyperparameter sweep and the learner and start-state study), the final
  validation bot score and the tournament Elo have Spearman ρ = 0.90.
- *Within the self-play scheme comparison* (one network, one reward, 12 policies): ρ = 0.97, and
  0.98 with the test-map bot score.
- *At full budget under Arena rules v1:* the four reward tanks bunch into bot scores of
  0.873–0.957, yet fall in exactly the order of their Elo (747, 914, 944, 951).

**Insight.** The belief was wrong. Over the range we trained in, the bot score is a nearly free
proxy for tournament strength. Near the ceiling the scores bunch together but keep the Elo order.

**Self-check.** The tournament includes the four bots among its 46 entries, so Elo is not fully
independent of the bot score. They are 4 of 45 opponents per entry, too few to produce a ρ of
0.97 alone.

**Carried forward.** If strength is this easy to measure, the open question is whether it says
anything about exploitability (pass 4).

## Pass 2. Is the reward ranking about speed, budget or final strength?

**Belief before.** Dense potential-based shaping learns fastest. It rates lowest at full budget
only because it trained for 0.6B steps against 1.0–1.5B for the others.

**Evidence.**
- *Classic rules, equal budget:* dense reaches a bot score of 0.5 after 79M steps on average,
  against 105M for shaped and 157M for binary. It ends highest at 250M (mean 0.85, against 0.79
  and 0.61) (`train_rewards.png`, left).
- *Arena rules v1 (one run each; `train_rewards.png`, right):*

  | Steps | Dense | The other three |
  |---|---|---|
  | 50M | 0.535 (last) | 0.571–0.601 |
  | 100M | 0.735 (first) | 0.668–0.728 |
  | 250M | 0.844 (last) | 0.863–0.888 |
  | 600M, matched | 0.873 (last) | 0.903–0.950 |

- *Arena v1 Elo:* dense rates 747 (CI 695–810), clear of the others (914–951).

**Insight.** Dense shaping speeds up the early climb under classic rules. Under Arena rules its
lead is brief, and its curve flattens lowest. Because dense is last even at a matched 600M steps,
the full-budget gap is not only a budget artefact, which the evaluation write-up had left open. On the
clock, binary and dense reach 0.7 first under Arena rules (105M steps, 1.0 GPU-hours). Shaped and
dense + OmniReset get there later (131M steps, 1.2–1.4 h).

**Self-check.**
- The Arena v1 comparison rests on one run per reward. A seed effect as large as the spread within
  the self-play scheme comparison (0.69–0.89 across PFSP seeds) could produce it.
- Under classic rules one shaped seed (0.887) beats both dense seeds, so "dense ends highest" holds
  for the mean only (pass 10).

## Pass 3. On-policy versus off-policy: why does DQN stall?

**Belief before.** DQN should match PPO's sample efficiency on the same frame-stack body. It was
written from scratch with replay, a target network, double and dueling heads, n-step returns and
an Ape-X exploration ladder.

**Evidence.**
- *Final bot score (150M steps):* every PPO seed scores above every DQN seed (lowest PPO seed
  0.539, highest DQN seed 0.452). Means: PPO 0.60, PPO + CSRL 0.69, PPO + CSRL + dodge drills 0.72,
  against DQN 0.40 and DQN + CSRL 0.44. No DQN run ever reaches 0.5
  (`train_onpolicy_vs_offpolicy.png`).
- *DQN's own diagnostics look healthy.* The mean absolute TD error falls from 0.22–0.26 to
  0.04–0.05, and the mean Q value settles at −0.08 to −0.09 with no sign of divergence.
- *Survival vs winning:* DQN dodges single shells better than PPO (0.68–0.74 against 0.42–0.53,
  `docs/evaluation.md` §2), yet it rates 502–519 Elo against PPO's 569–735.

**Insight.** The value function did not blow up, and the learner fit its targets. What it learned
is a policy that survives without winning, which points to exploration and credit assignment, not
fitting:
- A binary terminal reward reaches the Q targets only through 5-step returns chained back over
  hundreds of discounted steps (γ = 0.995).
- Exploration is ε-greedy over 54 joint actions. Each arena holds a fixed ε from an Ape-X ladder,
  0.4 down to 0.0007, and that rarely strings together the aim-and-fire sequence that wins.
- PPO's on-policy advantage estimates (GAE, λ = 0.95) push credit along the trajectory the current
  policy actually took.

**Self-check.** A small TD error is weak evidence of a good value function. With sparse terminal
rewards most targets are near zero anyway, so a nearly flat Q would also fit well. The exploration
explanation is an inference, not a measurement.

**Carried forward.** Start states interact with the learner: CSRL resets add 155 Elo for PPO and
nothing for DQN (`docs/evaluation.md` §2).

## Pass 4. Opponent sampling: how do passivity, strength and exploitability relate?

**Belief before.** The most exploitable policies would be the weakest ones.

**Evidence.**
- *Correlations across the 12 self-play policies:* the win rate of the exploiter test's attacker
  shows no clear relation with Elo (ρ = −0.33, 95% CI −0.77 to 0.32), with the test-map bot score
  (ρ = −0.24) or with the end-of-training draw rate (ρ = −0.41). Every interval includes zero.
- *The two policies hardest to beat get there differently:*
  - Naive seed 2 (attacker win rate 0.016) draws a quarter of its training games.
  - PFSP seed 0 (0.017) draws 3% and has the highest Elo of all (1079).

**Insight.** Against this attacker, Elo does not predict exploitability. A policy can be hard to
beat because it avoids fights or because it wins them, and the tournament cannot tell the two
apart. Exploitability has to be measured directly.

**Self-check.** The exploiter test's attacker is weak (75M steps against 250M-step victims), and
its win rates are small (0.016–0.221). The intervals are wide enough to hide a moderate relation.
Pass 5 asks whether stronger attackers agree with it.

## Pass 5. Do stronger attackers rank the victims the way the weak one did?

**Belief before.** A stronger attacker would raise every score but keep the order.

**Evidence.** This pass uses scores (draws count half), so PFSP seed 0 reads 0.023 against the weak
attacker here and 0.017 in pass 4.
- *Agreement between attackers over the 12 victims:*

  | Pair of attackers | Spearman ρ | Kendall τ |
  |---|---|---|
  | weak and victim-initialised | 0.40 | 0.27 |
  | weak and fresh 250M-step | 0.64 | 0.42 |
  | the two strong attackers | 0.66 | 0.48 |

- *Budget:* the fresh attacker's mean score keeps rising with its budget: 0.10, 0.16, 0.21, 0.25
  and 0.26 at 50, 100, 150, 200 and 250M steps. Each gain is smaller than the last, with no
  plateau yet.
- *Attacker type:* every victim falls to the victim-initialised attacker (0.53–0.80), which starts
  as strong as its victim. Fresh attackers find much less against some victims: 0.04–0.09 for naive
  seed 2, PFSP seed 0 and League seed 0.

**Insight.** The attackers rank the victims differently, so an exploitability ranking has to name
its attacker. The usual weak attacker agrees least with the strongest one.

**Self-check.** Each attacker is one training seed. The victim-initialised attacker also has a
different network from the weak attacker, so network and initialisation are confounded in that
comparison.

## Pass 6. Which measurements separate the schemes beyond the spread between seeds?

**Belief before.** The scheme is the main experimental variable, so it should explain most of the
variance in the main outcomes.

**Evidence.** With four schemes and 12 policies, η² averages 0.27 even when the scheme has no
effect. Against that baseline:
- the scheme clearly shapes the training draw rate (η² = 0.79);
- it plausibly shapes exploitability against the weak attacker (0.52) and the stuck share (0.44);
- under the two stronger attackers it explains little more than chance (0.39 and 0.35);
- for Elo and the bot scores it explains less than chance (0.19–0.23).

No Kruskal–Wallis test reaches p < 0.05. The closest are the draw rate (p = 0.053) and
exploitability against the weak attacker (p = 0.066).

**Insight.** The scheme shapes how a policy plays, above all how often it settles into a draw:
naive self-play draws 0.15–0.26 of its training games, against 0.01–0.13 for the others
(`train_selfplay_schemes.png`). At three seeds it leaves no measurable mark on strength.

**Self-check.** With three seeds per scheme, η² is noisy. A single unusual seed moves it
noticeably: League seed 0 rates 1027 Elo, against 809–812 for the other two League seeds.

## Pass 7. Memory or structure: where does EntityGRU's advantage come from?

**Belief before.** EntityGRU wins because its recurrent memory tracks an enemy that has left view,
under fog of war.

**Evidence.**
- *Elo:* EntityGRU rates 973, against 793 for MLP + GRU and 771 for the frame-stack MLP. Every
  EntityGRU seed beats every MLP seed. Its bot score also climbs faster and ends higher
  (`train_architectures.png`).
- *Recurrence alone:* MLP + GRU has the same recurrent core and gains only 22 Elo over the
  memoryless MLP.
- *Interventions:* wiping EntityGRU's memory every 30 steps changes its score against the chaser by
  +0.011, and hiding the enemy for 15 steps after each sighting costs 0.010.
- *Linear probes* decode the enemy's position from EntityGRU's state somewhat better at 1–15 steps
  after the last sighting (R² 0.23 and 0.14, against 0.19 and 0.04 for MLP + GRU). The memoryless
  MLP decodes best of all at 16–45 steps (0.23).
- *Reaction to what is visible:* hiding a visible enemy for one step shifts EntityGRU's action
  distribution by a mean KL of 0.60 nats, against 0.32 and 0.11 for the MLPs.

**Insight.** The belief was wrong: memory does not explain EntityGRU's advantage. The remaining
candidate is the encoder, attention over entity tokens plus a circular convolution over the lidar,
which reacts more strongly to the visible scene. This study did not test the encoder directly.

**Self-check.** Probes are linear, so a nonlinear memory could exist without showing up. The
networks also differ in parameter count, which this study did not control.

## Pass 8. What limits imitation of the LLM-written program?

**Belief before.** DAgger fixes behaviour cloning's covariate shift, so the student (Dodger) should
approach its teacher, Claude's Arena program.

**Evidence.**
- *Agreement with the teacher on all four action heads:* it rises from 0.30–0.34 after behaviour
  cloning to 0.41–0.44 after the first DAgger round (β = 0.5). It then falls back to 0.35–0.41 over
  the next two rounds (`train_imitation_dagger.png`). Meanwhile the teacher's share of the data drops from 1.0 to about 0.15, and
  the dataset grows to 262,144 states.
- *On the student's own new states* (agreement measured before retraining), agreement keeps rising
  (0.18 → 0.29), so the student meets states it can predict more often.
- *Both losses* (squared error and cross-entropy) show the same pattern.
- *Strength:* in the Arena v1 tournament the students rate 519 and 546 Elo, beside the chaser bot
  (512) and far below the teacher (1,020).

**Insight.** One DAgger round helps; two more do not. A cap near 0.4 joint agreement points to a
gap that three DAgger rounds did not close. The teacher decides by simulating where every shell
will fly. The student has to compress that planning into a reactive network from about a quarter
of a million labelled states, roughly 5,700 times fewer than the 1.5B agent-steps RL·Binary
trained on.

**Self-check.** Data volume and the representational gap are both plausible causes, and this
experiment cannot separate them. Joint agreement over four heads is a strict metric; per-head
agreement would be higher.

## Pass 9. Do policies adapt to the System 0 setting they trained with?

**Belief before.** System 0 is a fixed layer that any policy can use at play time.

**Evidence.** Six policies from the System 0 training and one from the Arena v2 training played 48
matches in each of three settings: no System 0, the dodge layer on every tank, and dodge plus aim
on every tank.
- *Training:* all six runs of the System 0 training end well above an even match against their
  training league (`train_system0_arms.png`).
- *Each setting is won by the policy trained in it.* In points per match: 10.65 for the policy
  trained without the layer, 8.92 for the dodge-trained policy, 9.58 for the aim-trained one.
- *Policies trained without the layer or with aim lose 30–52% of their points in another setting.*
  For example, Omni·aim falls from 9.58 [8.98, 10.21] to 5.71 [4.96, 6.44] and 5.38 [4.77, 6.00],
  and Omni·play from 10.65 to 5.23 and 5.17.
- *The dodge-trained policies lose less:* Omni·dodge goes from 8.92 to 8.04 and 6.60, and
  Sparse·dodge from 7.75 to 7.54 and 5.54.
- *Own dodging:* run without the layer, the policies trained with it escape 0.30–0.44 of the
  escapable five-shell volleys, against 0.78–0.84 for the policies trained without it.

**Insight.** The policies rely on the System 0 setting they trained with. Those trained with the
layer escape far fewer five-shell volleys on their own. Those trained without it, or with aim,
lose most of their edge elsewhere. The dodge-trained policies transfer best to play without the
layer.

**Self-check.**
- One seed per arm.
- For both dodge-trained policies, the drop without the layer is within the confidence intervals:
  Omni 8.04 [7.37, 8.73] against 8.92 [8.19, 9.62], and Sparse 7.54 [6.79, 8.29] against 7.75
  [7.15, 8.33].
- Every tank in a setting shares the same System 0 configuration, so this design never pits one
  tank with the layer against others without it.

## Pass 10. Which claims survive a seed-level audit?

**Test.** For each of seven headline claims: does every seed of the better arm beat every seed of
the other? With 3 seeds against 3, complete separation happens by chance 1 time in 20, so a claim
that compares a pair picked after the fact from several deserves less weight.

| Claim | Holds for every seed? | Verdict |
|---|---|---|
| EntityGRU is stronger than both MLPs (Elo; 3 seeds vs 4) | yes | keep |
| CSRL start states make PPO stronger (Elo; a planned pair, 3 vs 3) | yes | keep |
| PPO learns more than DQN in 150M steps (bot score; 9 runs vs 6) | yes | keep |
| PFSP is less exploitable than League (weak attacker) | yes | suggestive only: the extreme pair of four schemes, 3 vs 3 |
| PFSP is less exploitable than League (fresh 250M-step attacker) | no | drop |
| PFSP is less exploitable than League (victim-initialised attacker) | no | drop |
| Dense ends highest at 250M (bot score) | no: one shaped seed is higher | weaken to "highest mean" |

**Insight.** The findings that hold concern the network, the learner and the start states. The
weak ones concern the opponent sampling scheme and the reward, the two variables the project began
with.

---

## Synthesis

**Conclusions.**
1. **Strength is cheap to measure.** Bot score and Elo agree (ρ = 0.90 across 39 runs, 0.97 within
   the self-play scheme comparison).
2. **Exploitability is a separate measurement.** Elo does not predict it against the weak attacker
   of the exploiter test (ρ = −0.33, 95% CI −0.77 to 0.32). It grows with the attacker's budget,
   and its ranking depends on the attacker.
3. **Three choices change outcomes for every seed:**
   - the network (+180–200 Elo for EntityGRU);
   - the learner (each of the 9 PPO runs above each of the 6 DQN runs);
   - the start-state distribution (+155 Elo for PPO with CSRL resets).
4. **The opponent sampling scheme mainly changes how often a policy settles into draws.** Its
   exploitability ranking is suggestive against the weak attacker only.
5. **Planning and imitation.**
   - Claude's simulating program dodges best under Arena rules v1 (`docs/evaluation.md` §3).
   - Imitation recovered little of it (pass 8).
   - In Arena v2, each policy scored most in the System 0 setting it trained with (pass 9).

**Contributions.**
1. **Strength and exploitability, measured separately on the same policies.** Each of the 12
   self-play policies has a tournament Elo, scripted-bot scores and the scores of three attackers
   of increasing strength. The analysis shows which conclusions change with the attacker.
2. **Seed-level ablations of one training pipeline.** The network, the learner (on- vs off-policy),
   the start states, the reward, the opponent sampling and imitation are each varied on the same
   simulator, and seven headline claims are checked seed by seed.
3. **Evidence that a learned policy adapts to its hand-written layer.** Training with System 0 cuts
   a policy's own five-shell escapes from 0.78–0.84 to 0.30–0.44. It also makes most of the
   policy's strength depend on playing with the same layer.

**What we do not claim.**
- That any self-play scheme is the least exploitable in general, or that the scheme affects
  strength.
- That dense shaping is the fastest reward under every rule set.
- That DQN cannot work here: we tested one configuration at one budget.
- That EntityGRU's advantage is its encoder: we only ruled out memory.

## Threats to validity

- **Seeds:** two or three per arm, and one run per arm in the Arena v1 training, the stress test and
  the System 0 training. Effects smaller than the spread between seeds are not claimed.
- **Attackers:** every exploitability number is a lower bound from one attacker seed.
- **Budgets:** some arms differ (the Arena v1 dense run trained 0.6B steps). Pass 2 compares at
  matched steps where the logs allow it.
- **Maps:** the Arena v2 lineups use validation maps, the only Arena v2 measurements that do.
- **Hours:** training hours come from logged iteration speeds while several runs shared one GPU.
  They compare arms within an experiment, not across experiments.

## Open questions for the advisor

1. Should exploitability be reported per attacker, or summarised as the maximum over attackers? The
   ranking differs between the two.
2. Is a 5,700-fold gap in training data a fair reason to stop imitation after three DAgger rounds,
   or should the next step be a larger student dataset at equal compute?
3. For the hybrid controllers, is "trained and evaluated in the same System 0 setting" the right
   standard, or should we report the cross-setting matrix as the main result?

## What the outside reader changed

A reader outside the project checked every number against the notebooks and flagged where the
wording claimed more than the evidence allowed. The revision:

**Corrected seven numbers.** For example:
- PPO + CSRL's mean is 0.69, not 0.70;
- the 150M budget point is 0.21, not 0.22;
- the comparison budgets are 1.0–1.5B steps, not 1.5B;
- there were three DAgger rounds after behaviour cloning, not four.

**Weakened six claims:**
- exploitability and strength: "no clear relation", now reported with its interval;
- the PFSP–League ranking: now "suggestive";
- the scheme's effect under strong attackers: now compared with the no-effect level of η²;
- the source of EntityGRU's advantage: "memory does not explain it";
- the System 0 result: each policy scores most in its own setting, and the dodge-trained policies
  transfer;
- "every claim checked seed by seed": now "seven claims".

**Fixed the terminology:**
- added "attacker";
- replaced "co-adaptation" with adaptation to System 0;
- removed "robustness";
- defined the experiments, rule sets, stuck share and points per match.

**Made the notebooks print every quoted number,** including the confidence intervals of the rank
correlations and of the System 0 lineups.

## Reproduce

```bash
uv run carom-curves                      # runs/*/metrics.csv -> data/results/training_curves.json
cd notebooks && uv run jupyter nbconvert --to notebook --execute --inplace \
    01_training_curves.ipynb 08_results_analysis.ipynb
```
