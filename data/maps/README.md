# Map bank (`maps_v1.npz`)

Procedurally generated 16×16 arenas (1 m cells), indexed `grid[ix, iy]`, with 1 = wall.
Every map has border walls, 180° rotational symmetry (fair spawns for both tanks), and 4-connected free space.

| Family | Used for | Generator |
|---|---|---|
| blocks | train / val / test_id | 2–5 random rectangles, mirrored |
| rooms | train / val / test_id | 1–2 interior wall lines with 2-cell doors, mirrored |
| pillars | train / val / test_id | 6–12 single-cell pillars, spacing ≥ 2, mirrored |
| mazes | test_ood only (never trained on) | perfect maze on a 5×5 room lattice (2-wide corridors) ∪ its rotation |

Training families have wall fractions within [0.28, 0.45]. Mazes are defined by structure: they are more corridor-like (lower mean free-neighbour count).

| Split | Maps | Share of training families |
|---|---|---|
| train | 20,000 | 80% |
| val | 2,500 | 10% (tuning only) |
| test_id | 2,500 | 10% (reported results) |
| test_ood | 2,500 | held-out maze family |

Maps are deduplicated across all splits, and families are balanced within ±1 in every split.

Regenerate: `uv run carom-make-maps --seed 0 --out data/maps/maps_v1.npz`. This takes about 20 s and is deterministic; compare against `checksums.json` (sha256 per split):

```json
{
  "train": "ad86f3c8b51247764ee5325256c7468031ac39f65f64af509eb622607ff72545",
  "val": "9f6aba9b085e8a9615d06a39f3d013bded5a4e0dd9d60568f262cec440f6af76",
  "test_id": "643b107f7f6de3ced1cc6e8937d6949a8724b7eefa922613230a94edd6b7a4da",
  "test_ood": "37c58a4665ae24c40e2486e51281f01908e3ecfa86e8a3274e7454b37c1f82d8"
}
```

# Brawl bank (`brawl_v1.npz`, Arena v2)

33×33 m mazes (a 4 m room lattice with loops and open plazas, `env/brawl_maps.py`). There are 4,000 train, 400 val and 400 test maps; `test_ood` repeats the test set. `carom-make-maps --brawl` rebuilds the file exactly: the default seed is 2026, and a test checks it against the shipped file.
