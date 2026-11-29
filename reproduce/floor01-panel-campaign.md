# Panels reselected at a 0.1% detection floor (2026-09-23/24)

The published panel ladder kept a gene only when it was detected in at least 1% of the sampled
cells. That threshold is relative, so it can never admit a gene expressed only in a cell type rarer
than 1% of PBMC — pDC, cDC1, HSPC, platelet, erythroid and basophil programmes are excluded at any
sample size. This campaign lowered the floor to 0.1%, rebuilt the ladder from the same
1,048,576-cell statistics, and retrained the panels so that panel width is the only thing that
differs between the arms. CLEC4C and LILRA4 enter the new ranking at 21 and 22 of 15,114.

As-run configs: `configs/experiments/floor01-{2k,3k,6k,p15k}.original.json`.
Host scripts: `ops/gb10/floor01-campaign/`.
Checkpoints: `training/floor01_20260923/{2k,6k,p15k}/` on
[junidude14/PBISC](https://huggingface.co/junidude14/PBISC).

## Arms

| panel | genes | host | parts | validation loss |
|---|---:|---|---:|---:|
| 2k | 2,000 | sj_server_1 | 16/16 | 0.09676 |
| 6k | 6,000 | sj_server_1 | 16/16 | 0.13691 |
| p15k | 15,114 | sj_server_2 | 16/16 | 0.18703 |
| 3k | 3,000 | sj_server_2 | round 2, 2026-09-24 | — |

Identical 1x architecture (trunk 1024/1024/512/256, conditioning 512), data, seed, batch size,
learning rate, 16-part schedule, 50 deterministic DDIM steps and drawn support read-out.

## Scores

Held-out childhood SLE cohort (GSE135779), 42 donors, one frozen scANVI annotator, six-type gate,
scored on the **1,006 genes every panel contains**: the 2,980-gene benchmark panel intersected with
the smallest panel. A model cannot be charged for genes it has no output coordinate for, and the
2,980-gene panel is itself the benchmark's 6,000 variance-selected working genes intersected with
the 6k checkpoint's panel.

| arm | logFC r | top-50 DEG | composition L1 |
|---|---:|---:|---:|
| 2k | 0.348 | 53 | **0.131** |
| 6k | **0.399** | **81** | 0.181 |
| p15k | 0.344 | 62 | 0.297 |
| scSemiProfiler | 0.318 | 56 | 0.264 |
| PBiSC-VAE | 0.374 | 78 | 0.177 |

Widening the panel to 15,114 genes does not help: p15k has the worst composition L1 of the three
and loses the disease signal to 6k. 6k edges past the VAE baseline, but on the 1,006-gene axis
rather than the published 2,980-gene one, so the two numbers are not interchangeable.

Read-out controls on the same cohort and gate: scrambling the conditioning collapses the signal
(condflip −0.296, condperm 0.158, condmean −0.025 logFC r), and the proportion hint gains nothing
even when it is the true proportion (predicted 0.293 / 63, oracle 0.295 / 64).

## Panels wider than the eligible population

A finite ladder tier is a prefix of the eligible ranking, so the largest expressible tier at this
floor is 15,114. The full canonical panel — all 20,097 genes, no detection or measurement floor —
is published instead as an `hvg_selection.v1` adapter by
`ops/gb10/floor01-campaign/tools/build_full20097_panel.py`. The adapter records that it carries the
4,983 genes the ladder rejected, 306 of which were never detected in the 1,048,576-cell pass.

## Defects fixed on 2026-09-24

The unattended run stalled and then reported a finish it had not earned. All four are fixed in the
scripts under `ops/gb10/floor01-campaign/`:

1. `tools/gpu_queue.sh` waited for an already-running trainer with `systemctl is-active`. Trainer
   units are started with `RemainAfterExit=yes`, so they stay `active (exited)` once finished and
   the wait never ended: the queue sat idle for 4 h 47 m after training had completed. It now
   matches on `SubState=running` and also watches the panel wrapper, so a thermal pause cannot end
   the wait early. `tools/build_annotator.sh` carried the same trap.
2. `scoring/evaluate_all_2980.sh` hard-coded the analysis directory, so it looked for this
   campaign's generated cells in the previous campaign's tree and failed on the first set while the
   supervisor logged "campaign finished" with every metric empty. `ANALYSIS` is now overridable and
   `tools/benchmark_all.sh` passes it.
3. The same evaluator aborted the entire run on the first set whose cells had been pruned for disk.
   Such a set is now skipped with a warning, and `panel_2980_all_diffusion` is rebuilt only by a run
   that covered every set, so a subset run cannot quietly narrow it.
4. The proportion-hint arm was routed to the tag/epoch pipeline, which rejects a `16_pred` epoch. It
   now goes through `scoring/pipeline_prop.sh`, written for the pred/oracle pair shape, with the
   read-out variant selected by `TAG_PREFIX`.
