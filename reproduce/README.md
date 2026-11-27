# Reproduction scope

For the figure data, commands and panel coverage, use the [figure generation guide](../figures/README.md).

For expression-profile correlation and disease-effect agreement on reader-supplied tables, use the [gene profile comparison](evaluation/README.md).

The default release reference is **paper-2k-e3-ema**, the manuscript's frozen
2,000-output-gene epoch-3 EMA checkpoint. This is a manuscript reference, not a
claim that it outperforms all later or larger models.

- Original run: `s0_2k_allK_topup16_seed20260627_additive_v1`.
- Original checkpoint: `checkpoint_epoch_003.pt`.
- SHA-256: `12dc8d407c5ee5dfa2798286e90f80f6382b82bbd9fef438e9ea88b697593419`.
- Input gene axis: 20,097 genes, with train-fitted full-panel conditioning.
- Sampling: explicit CPU initial noise, deterministic DDIM (`eta=0`).
- Training family: all-cell/All-K with sealed recipes and top-up schedule.

Checkpoint epoch fields are zero-based in this lineage; the filename E3 is the
third epoch commit. The checkpoint's `global_step` and exposure records are the
authority. An epoch is one slot of the original 16-slot target schedule, not an
assertion that every training cell was consumed once.

Use the portable training profile and pinned dataset described in
`docs/TRAINING.md`. The original training environment used a development
PyTorch build; the release's CPU checks have a separately recorded environment.
Numerical validation does not promise bit-identical training across versions
and devices.

The manuscript's GSE135779 experiment uses donor pseudobulk derived from single
cells. It is distinct from measured bulk/scRNA calibration. The separate
calibration and manuscript artifacts are not silently included in the training
dataset. Full paper figure regeneration additionally requires its explicitly
versioned benchmark inputs and analysis dependencies.
