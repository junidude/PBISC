# Panels reselected at a 0.1% detection floor

Held-out childhood SLE cohort, 42 donors, scored on the **1,006 genes shared by all three panels** under one frozen scANVI annotator with a six-type gate. Every arm uses the 1x architecture (trunk 1024/1024/512/256, conditioning 512), the same data, seed, batch size, learning rate and 16-part schedule, 50 deterministic DDIM steps, and the drawn support read-out (each gene sampled from its own predicted detection probability, no threshold).

The panels come from the 1,048,576-cell selection pass re-ranked with the detection floor lowered from 1% to 0.1% of sampled cells. The published floor is relative, so it excluded every gene specific to a cell type rarer than 1% of PBMC at any sample size; the new floor admits them, and CLEC4C and LILRA4 enter at ranks 21 and 22 of 15,114.

| panel | genes | parts done | val. loss | logFC r | top-50 DEG | comp. L1 |
|---|---:|---:|---:|---:|---:|---:|
| 2k | 2,000 | 16/16 | 0.09676 | 0.348 | 53 | 0.131 |
| 6k | 6,000 | 16/16 | 0.13691 | 0.399 | 81 | 0.181 |
| p15k | 15,114 | 16/16 | 0.18703 | 0.344 | 62 | 0.297 |

| baseline | logFC r | top-50 DEG | comp. L1 |
|---|---:|---:|---:|
| scSemiProfiler | 0.318 | 56 | 0.264 |
| PBiSC-VAE | 0.374 | 78 | 0.177 |

Source: `/home/sj_server_1/PBISC/immun-pbmc-fm/model_8_sparse_data_diffusion/analysis/floor01_benchmark_20260923/metrics/summary_tidy.csv`

## Rare-population markers the published 1% floor excluded

| gene | population | rank of 15,114 | smallest panel |
|---|---|---:|---|
| CLEC4C | pDC | 21 | 2k |
| LILRA4 | pDC | 22 | 2k |
| CLEC9A | cDC1 | 3,793 | 6k |
| CD34 | HSPC | 821 | 2k |
| KIT | HSPC | 1,932 | 2k |
| GATA2 | HSPC | 644 | 2k |
| GP9 | platelet | 70 | 2k |
| ALAS2 | erythroid | 57 | 2k |
| MS4A2 | basophil/mast | 58 | 2k |

## Live status

| panel | state | part | step | step/s | loss | min/part | hours left |
|---|---|---:|---:|---:|---:|---:|---:|
| 2k | COMPLETED | —/16 | 764,249 | 0.0 | nan | 35.9 | 0.0 |
| 6k | COMPLETED | —/16 | 764,249 | 0.0 | nan | 59.6 | 0.0 |
| p15k | COMPLETED | —/16 | 764,249 | 0.0 | nan | 97.8 | 0.0 |

A run whose file stops advancing is paused, not lost: the trainer checkpoints at every schedule part, and the queue resumes it when the card is back under 65 C.

## Queue stages

| stage file | stage | restarts |
|---|---|---:|
| gpu_queue_spark-0110 | done | — |
| gpu_queue_spark-fa6b | done | — |
| legacy_bern | done | — |
| train_2k | complete | 0 |
| train_6k | complete | 0 |
| train_p15k | complete | 0 |
