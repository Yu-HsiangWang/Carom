# Documentation

Read these in order. Each one cites the files in `data/results/` and `src/` that support it.

1. [evaluation.md](evaluation.md): every result, with its table, its source file in `data/results/` and its caveats.
2. [methods.md](methods.md): the algorithms, their settings and the reasoning behind each choice.
3. [results_analysis.md](results_analysis.md): the results re-analysed in ten passes, with the terminology table, the contributions and the limits of each claim.
4. [design.md](design.md): the original design, including the alternatives we rejected.
5. [iterations.md](iterations.md): the changes that evaluation results forced, each with its evidence.

Experiment protocols by Yu-Hsiang (Vito) Wang:

- [stress_test.md](stress_test.md): stronger exploiters against the self-play policies, the adversarial fine-tune and the re-attack.
- [adversarial_maps.md](adversarial_maps.md): the evolutionary search for the map each self-play policy plays worst on.

Video production:

- [video_scripts.md](video_scripts.md): the scripts for the demo and the technical walkthrough, with the code lines shown on screen.

Every figure in [figures/](figures/) is drawn by a notebook in `notebooks/` from `data/results/` alone.
