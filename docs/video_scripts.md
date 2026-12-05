# Video scripts: the demo and the technical walkthrough

*Draft for the team to review, 2026-12-02. Nothing has been recorded yet.*

These are the scripts for the two course videos listed in [videos/README.md](../videos/README.md):

| Video | File | Length | Audience | Narration |
|---|---|---|---|---|
| Demo | `videos/demo.mp4` | 3–5 min (target 4:45) | a non-specialist; no code | about 630 words |
| Technical walkthrough | `videos/walkthrough.mp4` | 5–10 min (target 9:30) | an ML engineer | about 1,200 words |

Each segment gives its time, what is on screen, the narration, and where its numbers come from. The times assume about 140 spoken words per minute plus a few seconds for each screen change. Time a read-through before recording; each video ends with a cut list in case it runs long.

**Where the numbers come from.** Every number cites one of four files:
- **README**: [README.md](../README.md), by section name;
- **eval §N**: [docs/evaluation.md](evaluation.md);
- **methods**: [docs/methods.md](methods.md), by paragraph;
- **pass N**: [docs/results_analysis.md](results_analysis.md), by analysis pass ("analysis" for its Abstract and Synthesis).

Code anchors (`path:line`) match the code after the 3 December restyle. Check them again if the code changes before you record.

## Before you record

**Start the app.**

```bash
uv sync
```

```bash
uv run carom-web
```

Then open http://localhost:8000. No GPU is needed.

**App settings** (the labels as they appear in the app):
- **Showcase**: click **The lineup**, set **Matches** to 1 and **Speed** to 1×.
- **Dodge reflex** is on by default. A change takes effect at the next **Start**.
- **Controls** hides the left column for clean gameplay shots; **Live** opens the right column. Click a tank or its card to follow it there.
- To film the same map twice (reflex off, then on), draw it once with **Map → Draw a map**, **Save** it, and choose **My map** for both takes.
- Record at 1920×1080. Name raw clips after their IDs below (for example `videos/clips/D-A_showcase_lineup.mov`) and re-encode them with the ffmpeg command in [videos/README.md](../videos/README.md). Clips D-A and D-E can double as the README's gameplay clips.
- Record all app clips in one sitting, then the code shots, then the voice-over.

**Code shots** (walkthrough only): an editor with line numbers on, a font of at least 18 pt and the minimap hidden. Jump to each `path:line` anchor and highlight the lines the Screen notes name.

**Facts that are easy to mix up.** The scripts already respect these; keep them in mind if you ad-lib.
1. **Match length.** App matches last 3 minutes (README, Quick Start). Every Arena v2 evaluation used 2-minute matches (eval §3b), so "points per match" means points in 2 minutes.
2. **The measured lineup is older than the app's.** The "In the app" table in eval §3b measured Claude·Opus, Claude·Fable, stage-1 Omni and the four nets retrained with System 0. Today's **The lineup** replaced the two dodge-only nets among them with Sparse and Binary from the Arena v2 training, and that lineup "has not been measured". Say "an earlier version of this lineup".
3. **Which Claude program won the duels.** Elo 1020, K/D 1.29 and the best dodge rates (eval §3) belong to the Arena rules v1 program written by Claude Sonnet 5.5. That program is not in the app: Claude·Opus and Claude·Fable are seven-tank (Arena v2) programs. Don't caption an app clip as the measured duel program.
4. **The 512-Elo bot.** eval §3 calls it "Planner"; pass 8 calls it "the chaser bot (512)". Both mean the entry `chaser` in `data/results/tournament_arena.json`. The scripts say "a scripted bot".
5. **The Live column.** Its line "N of 9 moves held for 1.5 s avoid every shell" checks the nine constant moves, not System 0's 49 maneuvers. The red **reflex** badge next to PRESSES marks a dodge-layer swap.
6. **No human results.** No Play-mode games are logged yet (eval §6). Show Play mode as a feature and claim nothing about human players.
7. **Real-time budget.** The tick latencies in eval §7 are marked "measured during development; TBD". The walkthrough quotes only System 0's costs from eval §3b.

---

## Video 1: Demo (3–5 minutes, target 4:45)

**For** someone who has never trained a neural network. No code on screen.

**Story:** tanks teach themselves to fight → winning a lot is not the same as being hard to beat → an AI model can write a strong tank program → a hand-written reflex helps most when the tanks train with it.

**Plain words.** Say learned tank (not policy, agent or RL), practice method (not self-play scheme), tournament rating (not Elo), attacker (not exploiter), reflex (not System 0; it is the app's **Dodge reflex** switch, which runs System 0's dodge layer, eval §3b), graphics card (not GPU) and training run (not seed). Define "volley" on the slide where it first appears: up to five shells fired at once.

### Timed outline

| Time | Segment | On screen |
|---|---|---|
| 0:00–0:20 | D1. Cold open | Clip D-A, title overlay |
| 0:20–0:52 | D2. Why it matters | Slide D-S1 |
| 0:52–1:30 | D3. How a tank learns | Clip D-B, Slide D-S2 |
| 1:30–2:25 | D4. Trying to break them | Slides D-S3 and D-S3b, `figures/stress_test_attacks.png` |
| 2:25–3:00 | D5. An AI model writes a tank | Clip D-C, Slide D-S4 |
| 3:00–4:12 | D6. Seven tanks and a reflex | `figures/train_arena_v2_curriculum.png`, Clips D-D and D-E, Slides D-S5 and D-S6 |
| 4:12–4:45 | D7. What we learned; try it | Slide D-S7, Clip D-F, end card |

### D1. Cold open (0:00–0:20)

**Screen.** Clip D-A, full frame. Let two or three seconds of play run (ideally a ricochet) before the voice starts. Title overlay at 0:03: "Carom: robot tanks that teach themselves to fight".

> Seven tanks, one maze, and shells that bounce off the walls. Five of these tanks learned to fight through practice, mostly against versions of themselves. The other two are driven by programs that Claude, an AI model, wrote.

**Sources.** Five learned tanks and two Claude programs in **The lineup**: README, Quick Start.

### D2. Why it matters (0:20–0:52)

**Screen.** Slide D-S1, "Looking strong is not the same as being hard to beat":
- 2023: researchers trained an attacker against KataGo, a superhuman Go program. It found a blind spot, and an amateur player then won by copying the trick by hand.
- Our questions: Which training choices leave a learned controller with the fewest blind spots? How does it compare with a controller that an AI model writes as code?

> A controller that learns by playing itself can look strong and still hide a blind spot. In 2023, researchers beat a superhuman Go program by training an attacker to find one, and an amateur player then won by copying the trick by hand. So we asked which training choices leave a learned controller with the fewest blind spots, and how it compares with one an AI model writes as code.

**Sources.** The Go result and the research question: README, Research question and related work (Wang et al., ICML 2023).

### D3. How a tank learns (0:52–1:30)

**Screen.** Clip D-B: Watch mode, with the Live column following Omni. Add three callouts in the edit that match the panel's own labels: SEES (what the tank senses), THINKS (how strongly its network leans toward each drive, turn, turret and fire choice) and PRESSES (the keys it pressed). At "four things", cut to Slide D-S2, "Four things we varied":
- Who it practices against: its latest self, earlier versions of itself, the earlier versions it beats least, or a league with rival tanks.
- What it is rewarded for: winning only, plus hits, plus aiming at the enemy.
- Where practice games start: fair starts, set-ups close to a shot, or drills such as dodging incoming fire.
- How it learns: two kinds of trial and error, or copying a strong program.

> Each learned tank is a neural network. Fifteen times a second it reads the walls, the other tanks and the shells in flight, and chooses how to drive, turn, aim and fire. A new tank presses keys at random; practice nudges it toward what worked. We trained dozens of tanks this way, more than eight thousand games at a time on one graphics card, and varied four things: who they practice against, what they are rewarded for, where practice games start, and how they learn.

**Sources.** 15 ticks per second: eval §7. The four choices (drive, turn, turret, fire): the Terminology table in docs/results_analysis.md. Dozens of tanks trained from scratch, 8,192 arenas at once on one GPU, and the four things varied: README, What it Does. The options on Slide D-S2: methods, Sampling and Rewards.

### D4. Trying to break them (1:30–2:25)

**Screen.**
1. Slide D-S3: one tank and one attacker, with an arrow labelled "trained only to beat this tank". Caption: "12 duel tanks: 4 practice methods × 3 training runs, each with its own attacker".
2. Slide D-S3b, "Short-budget attackers, share of games won": 2–4% against the tanks that practiced against the earlier versions they beat least; 8–22% against the league. Tournament ratings: no clear order.
3. At "starting it as a copy", show `figures/stress_test_attacks.png` with only the orange bars at full strength (fade the grey and blue bars in the edit). Draw a dashed line at 0.5 labelled "above this line, the attacker comes out ahead". The grey bars count draws as half, so they read a little higher than the win rates on D-S3b; that is why the slide, not the figure, carries the 2–4%.

> But a tournament can't show which tank is easiest to beat on purpose. So we took twelve duel tanks, three from each of four practice methods, and gave each one its own attacker, trained only to beat it. With a short training budget, the attackers won just 2 to 4 percent of their games against tanks that had practiced against the earlier versions of themselves they beat least. The most elaborate method, a league with rival tanks hunting for weaknesses, was the easiest to attack, at up to 22 percent, and tournament ratings couldn't separate the methods at all. Then we made the attacker stronger by starting it as a copy of its target. It beat all twelve tanks, and the ranking disappeared.

**Sources.** Twelve tanks, three runs of each of four schemes; attackers with 75M steps against 250M-step targets: eval §1. Win rates 2–4% (PFSP) and 8–22% (League); Elo cannot rank the schemes: eval §1; README, Evaluation. The attacker started from its target's weights beat all 12 (scores 0.53–0.80), and the scheme ranges overlap under it: eval §8; README, Evaluation.

### D5. An AI model writes a tank (2:25–3:00)

**Screen.** Clip D-C under the first two sentences, captioned "Claude's seven-tank program in the app". At "After six rounds", cut to Slide D-S4, "Claude wrote a tank program":
- Six rounds of revision, each from a match report.
- The strongest tank in one-on-one duels: the highest rating (1020, though not by a clear margin over the best learned tanks), the most kills per death (1.29) and the best dodging against volleys of every size.
- Cost: $0.94 for the six rounds, plus $0.64 for a first try cut off at the output limit.
- A free model we ran on our own lab machine (Qwen2.5-Coder-7B) never wrote a program that landed a shot.
- Footnote: "Duel results are for Claude's one-on-one program. The app shows its seven-tank successors."

> Could an AI model simply write the controller? We gave Claude the rules, asked for a program, and sent back match reports so it could revise. After six rounds, its program was the strongest tank in one-on-one duels: the highest rating, though not by a clear margin, the most kills per death, and the best dodging. Those six rounds cost 94 cents, plus 64 for a first try that was cut off.

**Sources.** The loop (rules, program, match reports) and the cost: eval §5; README, Evaluation. Strongest duel tank (Elo 1020, CI overlapping the best RL tanks'; K/D 1.29; best dodge rate at every volley size): eval §3. Qwen2.5-Coder-7B: eval §5.

### D6. Seven tanks and a reflex (3:00–4:12)

**Screen.**
1. `figures/train_arena_v2_curriculum.png` ("A death cost made every recipe fight less"). Point at the drop after the "stage 2" line.
2. Clip D-D (reflex off): a tank caught by a volley.
3. Clip D-E (reflex on), with the Live column open and the red **reflex** badge appearing as the tank sidesteps.
4. Slide D-S5, "A hand-written reflex":
   - It looks about 1.5 s ahead at every shell in flight and tries 49 short escape moves. If the tank's own move would be hit, it swaps in the closest safe one.
   - It escapes every volley that can be escaped. (Volley: up to five shells fired at once.)
   - With the reflex on every tank, the tank trained with it won 48% of its matches; the same starting tank trained without it won 0%.
   - With the reflex switched off, the tanks trained with it escape 29–41% of five-shell volleys, fewer than before that training (57% and 75%).
5. Slide D-S6, "An earlier version of the app's lineup, 48 matches": points per match for the four tanks trained with the reflex, 8.3–9.0; Omni, 5.0; Claude·Fable, 2.1; Claude·Opus, 1.6.

> Next came seven-tank brawls with power-ups. When practice started docking them for every death, the tanks died two to three times less often, but three of the four also killed less. So we gave them a reflex, written by hand. It traces every shell about one and a half seconds ahead, tries 49 short escape moves in a quick simulation, and swaps in the closest safe one if the tank's own move would get it hit. With it, the tanks escaped every volley that could be escaped. And training with it mattered: with the reflex on every tank, a tank that trained with it won 48 percent of its matches, and the same starting tank trained without it won none. In 48 matches of an earlier version of this lineup, the tanks trained with the reflex scored 8 to 9 points a match, and Claude's programs about 2. The catch: switch the reflex off, and those tanks escape fewer five-shell volleys than before.

**Sources.** The death cost (2–3 times fewer deaths; three of the four killed less): README, Evaluation; eval §3b, the Arena v2 training. The reflex (1.47 s look-ahead, 49 two-phase maneuvers, keep-or-swap rule, every escapable volley): eval §3b, System 0. 48% against 0% with dodge on all seven tanks: eval §3b, the System 0 training table and its first bullet. 8.3–9.0 against 1.6–2.1 points per match: eval §3b, "In the app". 29–41% against 57% and 75%: eval §3b.

### D7. What we learned; try it (4:12–4:45)

**Screen.** Slide D-S7, "What we learned":
- A tank that wins a lot can still be easy to beat on purpose, and how easy depends on the attacker.
- An AI model wrote the strongest duel tank for under two dollars.
- A reflex helps most when the tank trains with it, and the tank then relies on it: test a tank with the exact setup it will ship with.

Then Clip D-F (drawing a map, then a duel on it). End card: "Carom", team names [TBD], course [TBD], repository link [TBD], "Quick Start in the README".

> What we take away: a tank that wins a lot can still be easy to beat on purpose, and how easy depends on the attacker. An AI model can write a strong controller for under two dollars. And a reflex helps most when the tank trains with it, so test a tank with the exact setup it will ship with. Try it yourself: play any tank, or draw a maze none of them has seen.

**Sources.** The first lesson: eval §1 and §8; pass 5. Under two dollars ($0.94 + $0.64): eval §5. Training with the layer, and relying on it: eval §3b; pass 9; analysis, Abstract ("training and evaluating a controller with the exact stack it will be deployed with"). No tank trained on a drawn map: README, Quick Start.

### Shot list: demo

| Clip | Mode and settings | Capture | Keep | Used in |
|---|---|---|---|---|
| D-A `showcase_lineup` | Showcase → **The lineup**; Matches 1; Speed 1×; Dodge reflex on; Random map; Controls hidden | A busy stretch with a ricochet kill and a tank sidestepping a volley, scoreboard in frame | 20 s | D1, W1 |
| D-B `watch_live` | Watch → Omni vs Claude·Opus; Live open; click Omni | The THINKS rows shifting as Claude·Opus comes into view, then a shot | 20 s | D3, W3 |
| D-C `watch_claude` | Watch → Claude·Opus vs Sparse | Claude·Opus dodging a volley or landing a bank shot | 12 s | D5 |
| D-D `reflex_off` | Showcase → The lineup on a saved map (My map); Dodge reflex **off** → Start | A tank hit by a volley | 8 s | D6 |
| D-E `reflex_on_live` | Same map; Dodge reflex **on** → Start; Live open on Omni + Dodge + Aim | The red **reflex** badge by PRESSES as the tank sidesteps | 12 s | D6, W9 |
| D-F `map_editor` | Map → Draw a map; Mirror on; drag to draw walls, right-drag to erase; Done; My map; Watch → Sparse + Dodge + Aim vs Claude·Fable → Start | A few strokes, then the first seconds of the duel | 15 s | D7 |
| D-G `play` (optional) | Play → vs Omni + Dodge + Aim; Fog of war on. W/S drive, A/D turn, the mouse aims, a click or Space fires | A team member playing while the tank dodges their shots | 15 s | B-roll in D3 or D7 |

**Assets.** Slides D-S1 to D-S7 (with D-S3b) and the end card, as described above. Figures `figures/stress_test_attacks.png` and `figures/train_arena_v2_curriculum.png`. Clips D-A to D-F, with D-G optional.

**If the demo runs long** (at 130 words per minute the narration alone takes about 4:50): drop the Slide D-S6 sentence from D6 (about 13 s) and keep the slide on screen silently; drop "plus 64 for a first try that was cut off" from D5 (about 4 s).

---

## Video 2: Technical walkthrough (5–10 minutes, target 9:30)

**For** an ML engineer. No background on the project assumed.

**Story:** the question and the short answer → one simulator on the GPU → where the learning happens (PPO, the network, opponent sampling, start states and rewards, DQN, DAgger) → System 0 → the stress test → what was hard and what we contribute.

**Narrators.** The team decides. A natural fit for W10 is Vito, who designed and ran the stress test (README, Individual Contributions).

### Timed outline

| Time | Segment | On screen |
|---|---|---|
| 0:00–0:40 | W1. Question and short answer | Slide W-S1 over Clip D-A |
| 0:40–1:15 | W2. One simulator, on the GPU | Slide W-S2; `src/carom/env/arena.py:280` |
| 1:15–2:10 | W3. Where the learning happens: recurrent PPO | `src/carom/rl/rollout.py`, `rl/gae.py`, `rl/ppo.py` |
| 2:10–2:55 | W4. The network | `src/carom/models/entity_gru.py`; `figures/train_architectures.png` |
| 2:55–3:50 | W5. Opponent sampling | `src/carom/rl/samplers.py`, `rl/league.py`; Slide W-S3; `figures/train_selfplay_schemes.png` |
| 3:50–4:50 | W6. Start states and rewards | `src/carom/env/csrl.py`, `env/omnireset.py`, `env/rewards.py`, `env/arena.py`; Slide W-S4; `figures/train_rewards.png` |
| 4:50–5:45 | W7. Off-policy: DQN | `src/carom/rl/dqn.py`, `rl/replay.py`; `figures/train_onpolicy_vs_offpolicy.png` |
| 5:45–6:35 | W8. Imitation: behaviour cloning and DAgger | `src/carom/rl/imitation.py`; Slide W-S5; `figures/train_imitation_dagger.png` |
| 6:35–8:05 | W9. System 0: a hand-written layer under the net | `figures/train_arena_v2_curriculum.png`; `src/carom/env/system0.py`, `env/aim.py`, `rl/brawl_trainer.py`; Clip D-E; Slide W-S6; `figures/train_system0_arms.png` |
| 8:05–8:50 | W10. Stress test: stronger attackers | `figures/stress_test_budget_curve.png`, `figures/stress_test_attacks.png`, `figures/stress_test_hardening.png` |
| 8:50–9:30 | W11. What was hard; contributions | Slides W-S7, W-S8, W-S9 |

### W1. Question and short answer (0:00–0:40)

**Screen.** Slide W-S1 over a dimmed Clip D-A:
- The question (README, Research question): "Which training choices make a learned real-time controller hard to exploit, and how do those learned controllers compare with a planner program written by an LLM?"
- The short answer (analysis, Synthesis; pass 10):
  - Strength is cheap to measure: the bot score and Elo agree (Spearman ρ = 0.90 over 39 runs).
  - Exploitability is a separate measurement: Elo does not predict it against the weakest of our three attackers (ρ = −0.33, 95% CI −0.77 to 0.32).
  - Choices that hold for every seed: the network (+180–200 Elo for EntityGRU), the learner (each of 9 PPO runs above each of 6 DQN runs), the start states (+155 Elo with CSRL).

> Carom trains robot tanks by self-play reinforcement learning in a simulator we wrote in PyTorch, attacks every trained policy to measure how exploitable it is, and compares the policies with controller programs written by Claude. The short answer, after a seed-by-seed audit: strength and exploitability have to be measured separately, and the choices that changed outcomes for every seed were the network, the learner and the start states. The opponent sampling scheme mostly changed how often policies settled into draws.

**Sources.** What Carom does: README, What it Does. The answer: analysis, Abstract and Synthesis 1–4; pass 10.

### W2. One simulator, on the GPU (0:40–1:15)

**Screen.** Slide W-S2:
- `env/` (arena, physics, sensors, maps, rewards, start states, System 0) → `rl/` (PPO, GAE, samplers, league, DQN, replay, imitation) → `eval/` (tournaments, Bradley–Terry Elo, exploiters, dodge drills, the oracle). `web/` steps the same `env/` code on CPU.
- 684,836 steps/s with the policy at 8,192 arenas on the GPU; 15,746 steps/s for the best CPU setting (256 arenas, on a CPU shared with other users' jobs).
- Rule sets: classic (the research runs: one shell, one ricochet, fog of war), Arena v1 (the Arena v1 training and the Dodger imitation: volleys of up to five shells, five ricochets, full information), Arena v2 (the Arena v2 and System 0 training: seven tanks, power-ups, respawns).

Then `src/carom/env/arena.py:280` (`TankArena.step`): one call steps every arena.

> All arena state lives in PyTorch tensors, so one call steps every arena. With the policy in the loop, that's about 685 thousand steps per second at 8,192 arenas, against under 16 thousand for the best CPU setting on the same machine. That gap paid for the seeds, the ablations and twelve exploiters. The web server steps the same environment code on CPU, so the app plays exactly what training saw.

**Sources.** Throughput, what it paid for, and the shared code path: methods, Design decisions (`data/results/throughput.json`). Rule sets: README, Evaluation. Module layout: README, Repository layout.

### W3. Where the learning happens: recurrent PPO (1:15–2:10)

**Screen.**
1. `src/carom/rl/rollout.py:49–135` (`collect_rollout`): line 93 (the policy acts), line 97 (the GRU state kept at each chunk start), line 131 (`compute_gae`: the advantages and value targets).
2. `src/carom/rl/gae.py:33–41`: the backward recursion.
3. `src/carom/rl/ppo.py:63–76` (`ppo_loss`): the ratio at 66–67, the clipped surrogate at 71, the value loss at 73.
4. `src/carom/rl/ppo.py:124–142` (`update`): the KL early stop at line 141 (1.5 × `target_kl` 0.02).

Optional B-roll: Clip D-B with the THINKS rows, the four action heads.

> All RL tanks use recurrent PPO, written from scratch. collect_rollout runs 64 steps in every arena, about a million agent-steps per iteration, and keeps the GRU state at each chunk boundary. compute_gae is the standard backward recursion, with gamma 0.995 and lambda 0.95. ppo_loss is the clipped surrogate with epsilon 0.2. The update runs at most two epochs and stops early once the mean approximate KL passes 0.03. Rollouts are cut into 32-step chunks that restart from the saved hidden state, shuffled into 16 minibatches, then discarded; the ratios always refer to the policy that collected the data, which makes this on-policy. One asymmetry: the critic sees the hidden enemy during training, and the actor never does.

**Sources.** methods, On-policy RL (64-step rollouts from 8,192 arenas × 2 tanks, about 1.05M agent-steps; γ = 0.995, λ = 0.95, ε = 0.2; up to 2 epochs with a KL stop at 0.03; 32-step chunks; 16 minibatches; why it is on-policy). The asymmetric critic: methods, Design decisions.

### W4. The network (2:10–2:55)

**Screen.** `src/carom/models/entity_gru.py`: lines 30–33 (the circular convolution over the lidar), 62–80 (the tokens and the mask for absent entities), 88 (attention). Then `figures/train_architectures.png`.

> The policy network is EntityGRU. The lidar goes through a circular convolution; the tank, the enemy and each visible shell become tokens for a transformer encoder; and a GRU core sits on top. Every EntityGRU seed rates above every MLP seed: 973 Elo, against 793 for an MLP with a GRU and 771 for a frame-stack MLP. Memory doesn't explain it. The GRU adds only 22 Elo to the MLP, and wiping EntityGRU's memory every 30 steps moves its score by 0.011. That leaves the encoder, which we didn't test directly.

**Sources.** Elo by network and the seed ordering: eval §2, Architecture. The 22 Elo, the memory wipe and the encoder: pass 7.

### W5. Opponent sampling (2:55–3:50)

**Screen.** `src/carom/rl/samplers.py`: lines 78–79 (play itself with probability `self_frac`, 0.2), 68–70 (FSP: uniform weights), 96–101 (PFSP: `(1 - win_rate) ** power`, power 2). `src/carom/rl/league.py:1–10` (main agent, main exploiter, league exploiter). Slide W-S3, the scheme table from eval §1:

| Scheme | Elo | Exploiter win rate ↓ |
|---|---|---|
| Naive | 948 (865–990) | 0.04 (0.02–0.07) |
| FSP | 963 (918–1006) | 0.07 (0.05–0.11) |
| PFSP | 973 (891–1079) | 0.03 (0.02–0.04) |
| League | 882 (809–1027) | 0.13 (0.08–0.22) |

Caption: mean of 3 seeds (lowest–highest seed). Then the right panel of `figures/train_selfplay_schemes.png`.

> Who a policy plays against is a sampler. Naive plays its latest self. FSP plays itself 20 percent of the time and otherwise a uniformly drawn past snapshot. PFSP weights snapshot i by one minus the learner's score against it, squared, so it practises against what it beats least. The tournament couldn't rank the schemes: League's own seeds differ by up to 218 Elo, while the four scheme means span 90. Weak exploiters did separate two of them, winning 2 to 4 percent against PFSP and 8 to 22 against League, but our seed audit rates that as suggestive only. And naive self-play ends one training game in five in a timeout draw.

**Sources.** The samplers and the league: methods, Sampling. The Elo spread, the exploiter win rates and the draws: eval §1. "Suggestive only": pass 10.

### W6. Start states and rewards (3:50–4:50)

**Screen.** `src/carom/env/csrl.py:1–10` (the docstring: the source paper and how its resets carry over to duels), then 248–257 (the point between spawn and goal, and the nearest valid candidate). `src/carom/env/omnireset.py:81–86` (success-guided weights, peaking at a 0.5 win rate) and 110–114 (the fixed 25% fair-spawn share). `src/carom/env/rewards.py:15–36` (the zero-sum duel reward) and `src/carom/env/arena.py:354–373` (`_potential`, the dense term). Slide W-S4:
- Learner × start states (eval §2): PPO with fair spawns 569 Elo, PPO + CSRL 724, DQN 519, DQN + CSRL 502.
- Rewards (eval §2): bot score at 250M steps under classic rules: binary 0.61, shaped 0.79, dense 0.85. Arena v1 Elo at full budget: 944, 914 and 747 (dense, trained 0.6B steps). One run per reward under Arena v1 (pass 2).

Then `figures/train_rewards.png`.

> CSRL, from a robot manipulation paper, rejection-samples a firing solution as the goal and starts the episode at the valid candidate nearest a point between that goal and the fair spawn; alpha, how far back toward the spawn that point may sit, grows during training. OmniReset samples a bank of drills, favouring the ones the policy wins about half the time. CSRL added 155 Elo for PPO, on every seed, and nothing for DQN. The duel rewards are zero-sum: binary, shaped with annealed hit events, and dense, which adds a potential-based aim and zone term. Dense climbed fastest under classic rules but rated lowest at full budget under Arena v1, at 747 Elo, and it was still last at a matched 600 million steps, so the gap isn't only training time.

**Sources.** CSRL and OmniReset: methods, Sampling; eval §2 ("adapted from a manipulation paper"). +155 Elo for PPO and nothing for DQN: eval §2; every seed: pass 10. Rewards: methods, Rewards. Dense: fastest early (pass 2), lowest Arena v1 Elo at full budget and last at a matched 600M steps (eval §2; pass 2).

### W7. Off-policy: DQN (4:50–5:45)

**Screen.** `src/carom/rl/dqn.py:39–46` (`epsilon_ladder`) and 65–97 (`learn`: the double-DQN target at 86–87, the Huber loss at 89, the target copy at 96–97). `src/carom/rl/replay.py:63` (`nstep`). Then the left panel of `figures/train_onpolicy_vs_offpolicy.png`.

> Next we swap the learner. DQN is also written from scratch: a dueling Q-network over the 54 joint actions, a replay buffer of about 2.1 million transitions, 5-step returns, double-DQN targets and an Ape-X epsilon ladder. Every PPO run beat every DQN run, and no DQN run reached a bot score of 0.5. Yet its diagnostics looked healthy: the TD error fell from 0.22–0.26 to 0.04–0.05, and DQN dodged single shells better than PPO. It learned to survive without winning. Our inference: a binary terminal reward reaches the Q targets only through 5-step returns chained over hundreds of discounted steps, and epsilon-greedy over 54 actions rarely strings together a winning aim-and-fire sequence.

**Sources.** The DQN design and "every PPO run beat every DQN run": methods, Off-policy RL. No DQN run reaches 0.5, the TD error, the dodge comparison and the inference: pass 3. Dodge rates (0.68–0.74 against 0.42–0.53): eval §2.

### W8. Imitation: behaviour cloning and DAgger (5:45–6:35)

**Screen.** `src/carom/rl/imitation.py:114–127` (`lead`: who drives this episode; the teacher's label is recorded every step) and 62–84 (`bc_loss`: squared error against the one-hot label, or cross-entropy). Slide W-S5:
- Data: 65,536 → 262,144 states (methods, Imitation).
- Agreement on all four heads: 0.30–0.34 after behaviour cloning → 0.41–0.44 after DAgger round 1 → 0.35–0.41 after rounds 2–3 (pass 8).
- Arena v1 Elo: students 519 and 546, teacher 1,020 (pass 8; eval §3).
- Single shells dodged: Dodger 0.47, the teacher 0.99 (eval §3).

Then `figures/train_imitation_dagger.png`. Optional B-roll: Clip W-A (Fable Clone against its teacher), captioned as in the walkthrough shot list.

> Dodger learns by imitating Claude's Arena program. Round zero is behaviour cloning on episodes the teacher drives. In DAgger round r the teacher drives with probability 0.5 to the r, and every label is kept, so the data grows from 65,536 to 262,144 states. Agreement with the teacher on all four heads rose from 0.30–0.34 to 0.41–0.44 after the first DAgger round, then fell back to 0.35–0.41. The students rate 519 and 546 Elo, level with a scripted bot; the teacher rates 1,020. The teacher plans by simulating every shell, and the student gets a quarter of a million labelled states, about 5,700 times fewer than RL·Binary's 1.5 billion agent-steps.

**Sources.** The teacher, the DAgger schedule and the data size: methods, Imitation. Agreement, Elo, the 5,700-fold gap and the reading of the teacher: pass 8. The 512-Elo scripted bot: eval §3 (see "Facts that are easy to mix up", item 4).

### W9. System 0: a hand-written layer under the net (6:35–8:05)

**Screen.**
1. `figures/train_arena_v2_curriculum.png`, for the first sentence.
2. `src/carom/env/system0.py:1–17` (the four steps in the docstring), 44–68 (`_library`: 9 constant moves, 16 turn-then-drive, 16 arc-then-straight and 8 pause-then-go, 49 in all), 316–358 (`choose`).
3. `src/carom/env/aim.py:112–168` (`aim_actions`: the lead point, the turret key, the trigger gate).
4. `src/carom/rl/brawl_trainer.py:250–260`: highlight line 252 (System 0 applied to the actions the arena steps) and line 258 (the buffer stores `a` and `logp`, the network's own sample).
5. Clip D-E (the reflex badge in the app).
6. Slide W-S6, "System 0 results" (eval §3b):
   - Five-shell volleys escaped (%), counting only those some maneuver can escape: no layer 59.6 (Omni) and 78.8 (Sparse); the older 9-move reflex 91.7 and 91.2; System 0, 100 and 100.
   - Cost: about 40 ms per control step for all 1,024 training arenas on the GPU (compiled); about 11 ms per tick for the NumPy twin in the app.
   - With dodge on all seven tanks, Omni retrained with the dodge layer wins 47.9% of matches; retrained without it, 0.0%.
   - Best of the six retrained nets against stage-1 Omni from the Arena v2 training, points per match with no layer / dodge on all / dodge + aim on all: 10.6 / 8.9 / 9.6 against 8.9 / 3.7 / 4.8; the 95% intervals do not overlap.
   - Without the layer, the nets retrained with it escape 28.6–41.4% of five-shell volleys; the nets they started from escape 56.7% (Omni) and 74.9% (Sparse).
7. `figures/train_system0_arms.png` (every run in both arms ends above an even match against its league).

> In Arena v2, a death cost taught the tanks to stay alive, but three of the four also killed less. So we put System 0 under the network: a hand-written dodge layer, plus an optional aim layer, in the spirit of shielded RL. Every control step it traces each hazard 1.47 seconds ahead. For each tank a hazard can reach, it rolls out these 49 two-phase maneuvers, plus last step's plan, with the arena's own physics. choose keeps the network's keys if a safe maneuver starts with them, and otherwise presses the first keys of the closest safe one. In the trainer, line 252 shields the actions the arena executes, and line 258 stores the network's own action and log-probability, so to PPO the layer is part of the environment. Against an exhaustive oracle over 2,097 maneuvers, System 0 escapes every escapable volley. Each net then won in the setting it trained in: with dodge on every tank, Omni trained with the layer won 48 percent of matches, and trained without it, none. The price: alone, the layer-trained nets escape only 29 to 41 percent of five-shell volleys, fewer than the nets they started from.

**Sources.** The Arena v2 death cost: eval §3b; README, Evaluation. System 0 (shielded RL, 1.47 s, 49 maneuvers plus last step's plan, the keep-or-swap rule, about 40 ms per control step over 1,024 arenas, the aim layer, the 2,097-maneuver oracle, every escapable volley): eval §3b. Each net wins in its own setting, 48% against none, 29–41% against 57% and 75%: eval §3b. Lines 252 and 258 are read from the code on screen.

### W10. Stress test: stronger attackers (8:05–8:50)

**Screen.** `figures/stress_test_budget_curve.png`, then `figures/stress_test_attacks.png` (all three attackers), then `figures/stress_test_hardening.png`.

> An attacker's score is only a lower bound, so our stress test attacked harder. Averaged over the twelve self-play policies, a fresh exploiter's score keeps rising with its budget, from 0.10 at 50 million steps to 0.26 at 250. An exploiter initialised from its victim's own weights beat all twelve, scoring 0.53 to 0.80, and under both new attackers PFSP's and League's ranges overlap. Fine-tuning the three most exploited policies against their exploiters did no better than a matched control. And a low fresh re-attack score is weak evidence: on five of the six fine-tunes, it scored below the best replayed exploiter.

**Sources.** eval §8 (the budget curve, the victim-initialised exploiter, the overlap, the hardening table and the re-attack finding); pass 5; README, Evaluation.

### W11. What was hard; contributions (8:50–9:30)

**Screen.** Slide W-S7, "What was hard":
- The headline ranking (PFSP hardest to exploit) held only against the weakest attacker (eval §8; pass 10).
- DQN fit its targets yet learned to survive rather than win (pass 3).
- Imitation stalled near 0.4 joint agreement after one DAgger round (pass 8).
- A hand-written layer changes what the network learns (eval §3b; pass 9). The aim runs also trained with an earlier aim rule that could park the barrel just outside the firing tolerance and hold the trigger; every evaluation uses the corrected rule (eval §3b).

Slide W-S8, "Contributions" (analysis, Contributions):
1. Strength and exploitability measured separately on the same policies: every self-play policy has an Elo, scripted-bot scores and the scores of three attackers of increasing strength.
2. Seed-level ablations of one training pipeline (network, learner, start states, reward, opponent sampling, imitation), with seven headline claims checked seed by seed.
3. Evidence that a learned policy adapts to its hand-written layer: run without the layer, policies trained with System 0 escape 0.30–0.44 of the escapable five-shell volleys, against 0.78–0.84 for policies trained without it (pass 9).
- Engineering: one PyTorch simulator for training and the app; PPO and DQN written from scratch; System 0 batched over 1,024 arenas, with a NumPy twin in the app at about 11 ms per tick (methods; eval §3b).
- What we do not claim: that any scheme is the least exploitable in general; that dense shaping is the fastest reward under every rule set; that DQN cannot work here; that EntityGRU's advantage is its encoder (analysis).

Slide W-S9, "Who built what": [TBD by the team; the README's Individual Contributions section is still TBD]. Pointers: README, `docs/evaluation.md`, `docs/methods.md`, `docs/results_analysis.md`.

> Four things were hard. Our headline ranking held only against the weakest attacker. DQN fit its targets and still learned to survive rather than win. Imitation stalled near 0.4 agreement. And a hand-written layer changed what the network learned. Our contributions: strength and exploitability measured separately on the same policies, against three attackers; seed-level ablations of one pipeline, with seven headline claims audited seed by seed; and evidence that a learned policy adapts to its hand-written layer. Every figure is drawn by a notebook from data/results alone.

**Sources.** The hard parts: eval §8, pass 10, pass 3, pass 8, eval §3b, pass 9. The contributions: analysis, Contributions. Figures from `data/results/`: README, Evaluation.

### Shot list: walkthrough

Most walkthrough footage is code and figures. The gameplay it needs:

| Clip | Mode and settings | Capture | Keep | Used in |
|---|---|---|---|---|
| D-A (reuse) | as in the demo | dimmed under the title slide | 30 s | W1 |
| D-B (reuse) | as in the demo | the THINKS rows: the four action heads PPO samples | 10 s | W3 (optional) |
| D-E (reuse) | as in the demo | the reflex badge as System 0's app twin swaps a move | 10 s | W9 |
| W-A `watch_clone` (optional) | Watch → Fable Clone vs Claude·Fable | the clone next to the program it imitates | 10 s | W8 B-roll |

Caption W-A "Fable Clone imitates Claude·Fable (Arena v2)", because the numbers on Slide W-S5 belong to the original Dodger, trained under Arena v1, not to this clone.

**Assets.** Slides W-S1 to W-S9 as described above. Figures `train_architectures.png`, `train_selfplay_schemes.png`, `train_rewards.png`, `train_onpolicy_vs_offpolicy.png`, `train_imitation_dagger.png`, `train_arena_v2_curriculum.png`, `train_system0_arms.png`, `stress_test_budget_curve.png`, `stress_test_attacks.png` and `stress_test_hardening.png`, all in `docs/figures/`. Code shots at the anchors above.

**If the walkthrough runs long** (at 130 words per minute the narration alone takes about 9:15), cut in this order:
1. W4: keep the Elo sentence and "Memory doesn't explain it", drop the rest (about 15 s).
2. W7: drop the "Our inference" sentence (about 15 s).
3. W10: drop the re-attack sentence (about 10 s).
4. W2: drop the web-server sentence (about 7 s).
5. W6: drop the OmniReset sentence (about 6 s).

## After recording

- Re-encode both videos and the clips with the commands in [videos/README.md](../videos/README.md), which also covers GitHub's 100 MB limit.
- Then replace the TBD lines in the README's Video Links section with links to `videos/demo.mp4`, `videos/walkthrough.mp4` and the clips.
