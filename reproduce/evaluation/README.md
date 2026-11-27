# Compare generated and observed gene profiles

Run these CPU comparisons on the same measured genes in two datasets. Each CSV or CSV.GZ must contain a unique `gene` column. The program aligns the two tables by gene ID. Preserve the same cell type, biological contrast and independent sample unit on both sides.

**Disease effects.** Start with fitted `logFC` values from matched differential-expression analyses. An optional Boolean `deg` column supplies each analysis’s existing DEG calls. The program reports Pearson correlation, slope, bias, error and direction agreement. With DEG calls it also computes overlap, precision, recall and F1. In the public sepsis T-cell example, 76 of 104 reference DEGs were also called among 217 generated DEGs (recall 0.731, precision 0.350).

```bash
python -m pip install numpy pandas huggingface-hub
python reproduce/evaluation/compare.py effects --example
python reproduce/evaluation/compare.py effects --observed observed_effects.csv --generated generated_effects.csv
```

The example reads two small [public source tables](https://huggingface.co/datasets/junidude14/PBISC-data/tree/fe44af3987179da9c7ca429818341f1db82d3d78/paper-data/2026-11-23/tables/bulk_gene_tests). DEG thresholds, donor handling, normalization and covariate adjustment belong to the analysis that supplied each table.

**Pseudobulk expression.** Sum cellular counts for one matched sample, optionally within one cell type, and provide a `count` column in each table. Each profile is scaled to one million counts on the supplied gene axis and transformed with natural log1p. Outputs are Pearson correlation, root-mean-square error and mean absolute error. Repeat separately for each independent sample. Missing cell-type populations should be omitted. If a metric is undefined, the JSON contains a null value and an explanation.

```bash
python reproduce/evaluation/compare.py expression --observed measured_counts.csv --generated synthetic_counts.csv
```
