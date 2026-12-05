# Adversarial maps

*Owner: Yu-Hsiang (Vito) Wang. Code: `src/carom/eval/advmaps.py`, `src/carom/cli/adversarial_maps.py`,
`scripts/adversarial_maps.sh`. Figures: `notebooks/09_adversarial_maps.ipynb`.*

## Why

The exploiter test and the stress test find a policy's blind spots with an *opponent* trained
against it. A controller can also fail because of *where* it plays: the 12 self-play policies were
trained and tested on maps from three generator families, and their scores against the bots barely
move between those maps and the held-out mazes (README §1). That says the average map is fine, not
that every map is. Here the opponents stay fixed, and the search runs over the map instead:

1. Does a search find valid maps on which a policy plays much worse than on random maps, and worse
   than on the worst map already in the bank?
2. Are those blind spots specific to one policy, or are the maps simply hard for every policy?
3. Do map attacks and opponent attacks (the exploiter test and the stress test) agree on which
   policies are fragile?

This is the environment-design side of the same question, in the spirit of adversarial environment
generation (PAIRED, Dennis et al., NeurIPS 2020), but used only to *evaluate* fixed policies.

## Design

| Part | Choice | Why |
|---|---|---|
| Policies | the 12 self-play policies (4 schemes × 3 seeds), classic rules | the same victims as in the exploiter test and the stress test, so the attacks can be compared |
| Opponents | the chaser, sniper and kiter bots | fixed and scripted: a map can only hurt a policy through the policy |
| Fitness | the policy's mean score against the three bots on the map (win = 1, draw = ½); lower is more adversarial | the "vs bots" measure used throughout the README |
| Search space | the map generator's own validity rules (`env/maps.py`): wall border, 180-degree symmetry (duel spawns are mirror images), one connected floor, a spawn at least 6 m from its mirror image, wall fraction 0.28–0.45 like the training families | a found map is one the rules allow, not a degenerate arena |
| Search | (μ + λ) evolution: 64 maps, the 16 best kept; children flip 1–4 mirrored cell pairs or copy a mirrored rectangle from a second parent; 25 generations starting from 64 validation maps | simple, and every child stays in the search space |
| Games | each generation plays 8 games per map per bot (games are credited to the map they were played on); a kept map adds its new games to its old ones | a map that looked bad by luck is re-measured before it can stay on top |
| Final scores | the found map (and the next two), the worst map of generation 0 and the policy's random test maps are re-scored with **256 fresh games per bot and a new seed** | the search's own best score is the minimum of noisy estimates and biased low (winner's curse) |
| Transfer | every policy plays every policy's found map, 128 games per bot | separates policy-specific blind spots from maps that are hard for everyone |

The worst map of generation 0 is the control: it is what one gets by *picking* the worst map from
the existing validation bank, at no search cost. The search has to beat it to show that it found
something the bank does not contain.

## Running it

Needs the finished self-play runs (`runs/E1_*`), as the stress test does. On the GPU box:

```bash
bash scripts/adversarial_maps.sh all              # 12 searches, transfer, report (~1-2 h on one GPU)
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/09_adversarial_maps.ipynb
```

`ADVERSARIAL_MAPS_PARALLEL` (default 3) sets how many searches share the GPU. Each stage can be re-run; a policy
whose search file exists is skipped.

To watch a policy on its own adversarial map in the web app:

```bash
bash scripts/adversarial_maps.sh export-app      # models/registry_adversarial_maps.json + models/adversarial_maps/: two self-play policies
uv run carom-web --registry models/registry_adversarial_maps.json
```

Then **Watch** (one of those two policies against a bot), **Map → Draw a map → Load**, and pick
`data/maps/adversarial/<policy>.json`.

## Outputs

- `data/results/adversarial_maps/<policy>.json`: the search curve, the found maps and every fresh score;
- `data/results/adversarial_maps_transfer.json`: the 12 × 12 transfer matrix;
- `data/results/adversarial_maps.json`: the summary the notebook reads (one row per policy, with the
  stress test's attack scores next to the map drop);
- `data/maps/adversarial/<policy>.json`: each found map in the map editor's file format;
- `docs/figures/adversarial_maps_found_vs_baseline.png`, `adversarial_maps_search_curves.png`, `adversarial_maps_gallery.png`,
  `adversarial_maps_transfer.png`.

## Choices and their limits

- **One search per policy** (seed 0). A second search seed would show how repeatable the found map
  is; the transfer matrix partly covers this, since it plays every found map against every policy.
- **The fitness uses the bots, not other policies.** Against a learned opponent the map's effect
  would mix with that opponent's own blind spots.
- **The search space is the generator's rules, not its families.** A found map can look unlike the
  blocks, rooms and pillars the policies trained on; it is out of the training *distribution* while
  inside its *rules*. The wall-fraction bound keeps it from being an empty arena or a solid maze.
