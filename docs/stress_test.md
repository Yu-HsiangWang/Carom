# Stress-testing and patching exploitability

*Owner: Yu-Hsiang (Vito) Wang. Code: `src/carom/eval/hardening.py`, `src/carom/cli/stress_test.py`,
`selfplay=harden` (`src/carom/rl/samplers.py`, `src/carom/rl/trainer.py`), `scripts/stress_test.sh`.
Figures: `notebooks/07_stress_test.ipynb`.*

## Why

The headline result of the self-play scheme comparison and the exploiter test
(`docs/evaluation.md` §1) is that PFSP gives the hardest policies to exploit and the AlphaStar-style
league the easiest. That ranking rests on one kind of attacker: a fresh MLP+GRU exploiter trained
for 75M steps, against victims trained for 250M. The evaluation itself notes that these rates only
bound exploitability from below. Two questions follow, and they are the two halves of the
project's research question (*which training choices make a learned controller hard to exploit?*):

1. **Is the ranking real?** If stronger attackers find large exploits, does PFSP < League still
   hold, or did the weak attacker just fail everywhere?
2. **Can a blind spot be patched?** Gleave et al. (ICLR 2020) fine-tuned victims against their
   adversary and found the patch held against that adversary, while a newly trained one could still
   win. Does the same happen here, and does a patch cost general strength?

## Design

| Stage | What | Per victim | Budget |
|---|---|---|---|
| 1. Attack | **Fresh** exploiter: MLP+GRU, new seed (1), against the frozen self-play policy | 12 victims | 250M steps, equal to the victim's own. Its 20/40/60/80% checkpoints give the attacker-budget curve |
| | **Victim-initialised** exploiter: starts from the victim's own EntityGRU weights | 12 victims | 75M, the exploiter test's budget, so the comparison isolates the initialisation |
| 2. Harden | **Adversarial fine-tune** (`selfplay=harden`, `adv_frac=0.5`): warm-start from the victim's weights *and* opponent pool; half of the arena groups face the exploiters found in stage 1 (the exploiter test's, the fresh one and the victim-initialised one), the rest keep PFSP self-play | the 3 most exploited victims | 100M, binary reward, lr 1e-4, entropy 0.001 (the fine-tune settings of the Arena v1 training) |
| | **Matched control**: identical (same pool, exploiters loaded, budget, step size, seed) except `adv_frac=0` | same 3 | same |
| 3. Re-attack | The stage-1 fresh recipe (same seed, architecture and budget) against each hardened and control policy | 6 policies | 250M |

**Why a control.** Fine-tuning for 100M more steps changes a policy whether or not it meets the
exploiters, so "the exploiter now wins less" alone does not show that adversarial training worked.
The control fine-tune separates the two (the same logic as the fan-drill control in `docs/evaluation.md` §3).

**Why re-attack instead of replaying the old exploiters only.** Replaying the exploiters the patch
trained against measures memorisation of known exploits. A fresh attacker measures whether the blind
spot is closed. The report keeps both.

**Measures** (all on the 2,500 held-out test maps, 1,024 games per pair unless noted):

- *known*: score of each training exploiter against the original, adversarial and control policy;
- *fresh*: score of the fresh attacker (stage 1 for the original, stage 3 for the fine-tunes);
- *strength*: mean score against the four scripted bots (256 games each), and head-to-head
  score of each fine-tune against the original (0.5 = even), so a patch that costs strength shows.

## Running it

### Before you start

The stress test attacks Henry's finished self-play policies, so it needs their runs (`E1_*`) under
`runs/`, plus the exploiter test's runs (`E7_*`) for the comparison. Either run on the GPU box that
already has them, or copy the small files over with rsync (policies, configs and the self-play
opponent pools, not the training logs):

```bash
REMOTE=user@host   # the GPU box that holds Henry's runs
for g in 'E1_*' 'E7_*'; do
  rsync -az --prune-empty-dirs --include "$g/" --include "$g/final.pt" --include "$g/config.yaml" \
    --include "$g/pool/***" --exclude '*' "$REMOTE:~/henry/tankleague/runs/" runs/
done
ls runs/E1_*/final.pt | wc -l    # expect 12
```

### Commands

```bash
uv sync
bash scripts/stress_test.sh all   # stages 1-3 + report, writes data/results/stress_test_*.json
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/07_stress_test.ipynb
```

Every stage can also run alone (`attack`, `harden`, `reattack`, `report`), and every stage is
idempotent: re-running skips finished runs and resumes crashed ones. Settings:

- `STRESS_TEST_PARALLEL=3` jobs at once (each needs about 4–4.5 GB of GPU memory);
- `STRESS_TEST_GPUS=0,1,2,3` spreads the jobs over several GPUs (`carom-queue --gpus`); then set
  `STRESS_TEST_PARALLEL` to a multiple of the GPU count;
- `STRESS_TEST_EXTRA="num_envs=4096"` adds Hydra overrides to every training job (e.g. for a smaller GPU).

### Compute (RTX 4090 estimates from the measured times of Henry's self-play runs)

| Stage | Jobs | One GPU, 3 at a time | 4 GPUs |
|---|---|---|---|
| Attack | 12 × 250M MLP+GRU + 12 × 75M EntityGRU, then scoring 84 checkpoints | ~5–6 h | ~1.5–2 h |
| Harden | 3 × 2 × 100M EntityGRU | ~1 h | ~20 min |
| Re-attack | 6 × 250M MLP+GRU | ~2 h | ~40 min |
| Report | evaluation only | ~20 min | ~20 min |

### Outputs

- `data/results/stress_test_attack.json`: one row per exploiter checkpoint (`variant`: `e7` for the
  exploiter test's exploiters, `fresh` or `init`; `victim`, `steps`, `score`, `final`);
- `data/results/stress_test_plan.json`: which victims were hardened and against which exploiters;
- `data/results/stress_test_reattack.json`: stage-3 scores;
- `data/results/stress_test_hardening.json`: the per-victim comparison above;
- `docs/figures/stress_test_budget_curve.png`, `stress_test_attacks.png`, `stress_test_hardening.png`.

## Choices and their limits

- **Victim selection for stage 2** picks the 3 victims with the highest best-attack score: patching
  is only measurable where there is something to patch. The selection is reported, and
  `carom-stress-test harden-jobs --victims league_s2 pfsp_s0 ...` overrides it.
- **One seed per fine-tune and per attacker.** The noise floor is the spread between seeds of the
  same self-play scheme (`docs/evaluation.md` §1); differences smaller than that are not claimed.
- **The victim-initialised attacker** shares the victim's architecture and starting skill, so it
  searches for exploits among competent strategies rather than from random play. It is a heuristic
  attacker, not one taken from a specific paper.
- **Binary reward for the fine-tunes.** The self-play policies trained with the sparse (`shaped`)
  reward, whose hit bonus anneals to zero halfway through training, so the victims finished on what
  is effectively the binary reward. Restarting the hit bonus in a fine-tune would change the
  objective.
