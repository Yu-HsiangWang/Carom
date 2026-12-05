# Trained models

The checkpoints the web app plays, plus two more nets from the System 0 training, kept for the evaluation tables. Each is a PyTorch file of about 3.6 MB that runs on CPU. `registry.json` is the app's lineup: `carom-web` reads it (its `--registry` option), and `carom-export-models` writes it when it exports finished runs from `runs/`.

| File | Name in the app | What it is | In the app |
|---|---|---|---|
| `omni.pt` | Omni | RL·Omni from the Arena v1 training (dense reward, OmniReset drills) after Arena v2 stage 1: seven-tank self-play | lineup |
| `sparse.pt` | Sparse | RL·Sparse after Arena v2 stage 3: kill/death reward, power-ups and dodge drills | lineup |
| `binary.pt` | Binary | RL·Binary after Arena v2 stage 1 | lineup |
| `dense.pt` | Dense | RL·Dense after Arena v2 stage 3 | selectable |
| `fable_clone.pt` | Fable Clone | Dodger retrained for Arena v2: imitates Claude·Fable's program (behaviour cloning + DAgger) | selectable |
| `omni_dodge_aim.pt` | Omni + Dodge + Aim | System 0 training, in-training arm, from stage-1 Omni: trained with System 0's dodge and aim layers | lineup |
| `sparse_dodge_aim.pt` | Sparse + Dodge + Aim | System 0 training, in-training arm, from stage-3 Sparse: trained with dodge and aim | lineup |
| `omni_dodge.pt` | – | System 0 training, in-training arm, from stage-1 Omni: trained with the dodge layer only | no; kept for the System 0 tables |
| `sparse_dodge.pt` | – | System 0 training, in-training arm, from stage-3 Sparse: dodge layer only | no; kept for the System 0 tables |

"Lineup" entries make up the Showcase preset; "selectable" ones can be picked in any mode. Claude's two Arena v2 programs, Claude·Opus and Claude·Fable, are code rather than weights: their registry entries point into `data/results/codegen_v2/`. Results for every net are in [docs/evaluation.md](../docs/evaluation.md#3b-arena-v2-seven-tank-brawls-with-power-ups) §3b.
