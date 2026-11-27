# Build the main figures from public data

From the repository root, install the plotting dependencies into a Python 3.11+ environment and select a figure. The default workflow runs on CPU and does not install a deep-learning runtime. It automatically downloads the numerical tables for the requested figure from the pinned Hugging Face dataset and checks their SHA-256 values against its asset index.

~~~bash
python -m pip install -r figures/requirements.txt
python figures/build.py --figure 4 --output-dir outputs/figures
python figures/build.py --figure all --output-dir outputs/figures
~~~

Use any figure number from 1 through 7. The output directory contains one PDF per requested figure. Multi-page PDFs group related panels into separate pages. The PDFs are numerical redrawings with new page layouts. Three PowerPoint files reproduce the original editable data marks for panels 1d/e, 3g and 5n/o. The build also saves the input paths and checksums in an inputs JSON and the Figure 2 replicate audit when applicable. Use the optional **--cache-dir** argument to choose a download cache. The public release is [PBISC-data, revision fe44af3](https://huggingface.co/datasets/junidude14/PBISC-data/tree/fe44af3987179da9c7ca429818341f1db82d3d78/paper-data/2026-11-23).

## Figure numbers

`figures/build.py` and the table below use the figure numbers of the data release of 23 November 2026. The manuscript was renumbered afterwards.

| `--figure` | Manuscript |
| --- | --- |
| 1 | Figure 1 |
| 2 | Extended Data Figure 1 |
| 3 | Figure 2 |
| 4 | Figure 3 |
| 5 | Figure 4 |
| 6 | Figure 5 |
| 7 | Figure 6 |

Some panels were revised after that release. Two examples are the mixing score of Figure 2g, which the manuscript reports before Harmony integration, and the mortality analysis of Figure 6, which the manuscript reports at the first eligible draw. The tables of the revised panels are in the [data release of 28 November 2026](https://huggingface.co/datasets/junidude14/PBISC-data/blob/0096144c84d1043b9ddaae80a3157c8dcf1c8083/paper-data/2026-11-28/figure_guide.md), which uses the figure numbers of the manuscript.

## Coverage by panel

| Figure | Panels | What this build produces |
| --- | --- | --- |
| 1 | a, b | Workflow and architecture schematics are available in the manuscript. The earlier native slide is required to recreate their exact artwork. |
| 1 | c–f | Training-cell totals, healthy and disease composition, disease-category and cell-type fractions, and split sizes. Panel c summarizes cell counts. The original d/e rings are also written to Figure1-de.pptx. |
| 1 | g | Four observed/generated PCA density views at steps 0, 17, 33 and 50 using the released half-unit bins. Each view has 4,096 generated states and the same 4,362-cell reference. The original four point layers used individual coordinates. |
| 2 | a–q | All 17 analyses. Reuses the released Figure 2 renderer, including all six gene contexts, four widths, comparator levels and 370 plotted replicate measurements. |
| 3 | a–c | The earlier workflow slide supplies the original diagrams. |
| 3 | d–g | Held-out ImMicro gene profiles, RNA depth, six-type composition and source-mixing iLISI. The profile lines use 35-gene rank bins. Figure3-g.pptx contains the original 25 native iLISI marks. |
| 3 | h–j | The original UMAP overlays need the frozen display coordinates. |
| 3 | k–n | Composition L1, coverage, median pseudobulk Pearson r and precision across 5, 10, 20 and 40 reference donors. Shows the five folds and their mean and sample SD. |
| 3 | o, p; q–v | The pipeline does not draw the two original distribution-score panels or donor-paired scatter layers. Recreating the latter requires the paired observations, cell assignments and original selected units. |
| 4 | a; b–e | The input schematic and single-cell UMAP views require the original layout and embedding selections. |
| 4 | f–k | Paired sepsis and COVID gene profiles, depth distributions and compositions. Gene profiles use released three-reference means; histograms are averaged across the fixed references. |
| 4 | l, m | Source-mixing summaries with the released reference-level SD. The source table does not contain individual iLISI dot coordinates. |
| 4 | n | Reference-specific native limma–voom coefficient correlations and DEG recall, precision and F1 from matched eligible samples. Open points are contributing references and filled points and whiskers give mean and sample SD. |
| 4 | o–r | The released means summarize groups. The original marker heatmaps used donor-condition columns. |
| 5 | a; b–e | Schematic and UMAP artwork require the earlier layout and frozen display coordinates. |
| 5 | f, h; g, i | The gene-profile clouds are omitted. RNA-depth curves use the released source-specific density bins. |
| 5 | j–l | Six-type donor-balanced composition across conditions and pre-PCA source mixing. |
| 5 | m | Original within-condition donor marks are omitted. |
| 5 | n, o | All 42 programme effects and intervals across the three sources. Figure5-no.pptx contains the native 178-shape data row, including the paper's significance markings. |
| 5 | p, q | T- and B-cell gene tests by cohort and source (Real and PBISC). Colored points use the released DEG flag. The original selective gene annotations are omitted. |
| 5 | r–t | Unpaired logFC correlations, fixed-rule DEG recall, and the independently recomputed Real-DEG ranking AUROCs for both generated sources. |
| 6 | a, b | Case-cell abundance as percentages within the reported parent population for 14 sepsis and 13 COVID states. The display includes measured scores of zero. Undefined values remain absent. |
| 6 | c, d | Localization counts are available. The UMAP display coordinates are required for the original overlays. |
| 6 | e, f | Real-reference same-state correlations using median and interquartile range for each source. Individual profile points are omitted. |
| 6 | g, h | The original sample-level marker profiles are required for the heatmap columns. |
| 7 | a; b | Panel a is a study diagram. Panel b draws the WHO-by-source counts for 276 draws and pooled last-draw outcomes for 66 patients (55 survivors, 11 deaths). |
| 7 | c, d | Combined-source internal slopes and mortality AUCs, 95% CIs and q values for the five severity and three mortality features shown in the manuscript. q is adjusted over 43 cell types per endpoint. The default forest shows combined results. |
| 7 | e–j, including f1/f2 and g1/g2 | Default shows **one median per released source and clinical group**. The tables require ≥3 patients in each group, so the Real death-group median is unavailable. The individual-point option below adds the original companion visits, subject to the upstream study's terms. |
| 7 | k, l | External effect estimates, 95% CIs, number of directly mapped cohorts and q for all 18 severity and three mortality candidates. Unavailable direct estimates have no point. The original diagram and cohort-specific artwork are omitted. |

### Individual Figure 7 points

The default build uses the Hugging Face release alone. To draw individual marks in panels e–j, install the additional clinical-analysis dependencies and explicitly request the original pinned [companion study source](https://github.com/paperhwi/PBISC_scRNAseq/tree/ca389cb46c151b17001404816b52343008471571). The optional run applies the analysis code's 43-type denominator and rank transformation and writes only the plots and input receipt. Choose a separate output folder to keep both displays.

~~~bash
python -m pip install 'scipy>=1.13,<2' 'statsmodels>=0.14,<1'
python figures/build.py --figure 7 --companion-points --output-dir outputs/figure7-companion
~~~

The strip x-jitter is deterministic. Shapes encode source, with diamonds for Real and circles for PBISC. Black bars indicate pooled medians. Severity uses WHO grade on each draw; mortality uses one last eligible draw per patient. The internal coefficient null is 0 for severity and 0.5 for mortality AUC. A higher mortality AUC means the feature tends to have a higher value among patients who died. Panel coverage and the inputs required for omitted artwork are listed in the table above.

### Verify the build

From the repository root, run the integration test. It renders all seven figures, checks the scientific input version and 370 Figure 2 replicate marks, and checks the editable shape counts. Its default cache is temporary; set the FIGURE_TEST_CACHE environment variable to reuse an existing Hugging Face download cache.

~~~bash
python -m unittest discover -s figures
~~~

## Clinical analyses and supplementary rank comparison

The external analysis starts from the 252 published cohort-level estimates and recomputes all 126 result rows, including direct and proxy mapping families, single-study estimates and sensitivity analyses. It uses only the pinned Hugging Face release. The discovery analysis starts from the pinned companion visit table and fits 43 patient-weighted, cluster-robust severity regressions and 43 last-draw mortality comparisons. It checks the effects, intervals, P values and within-endpoint BH q values against the published screen. Use external or discovery to run one analysis or both to run and check all results. Supply --visits to use a checksum-verified local copy of the companion CSV.

~~~bash
python -m pip install 'scipy>=1.13,<2' 'statsmodels>=0.14,<1'
python figures/clinical_statistics.py both --output-dir outputs/clinical
~~~

For Supplementary Figure 28, the native plot reads the 72 rank-by-budget observations directly from Hugging Face and writes an editable PowerPoint figure. A PDF output additionally requires LibreOffice on the system path.

~~~bash
python figures/s28.py --output outputs/figures/SupplementaryFigure28.pptx
~~~

The central release pins are in [releases/study.json](../releases/study.json). Figure 2c also checks the sorted Ensembl gene set of every panel against its SHA-256 fingerprint in [gene_panel_composition.csv](gene_panel_composition.csv). The six rows summarize the HVG and literature selection reasons in the frozen panel records. The membership check hashes UTF-8 gene IDs sorted lexically, joined by one newline, with a trailing newline.

The main figure checks cover public-table replay and plotted effect estimates. They do not refit participant-level expression models or repeat training. Native shape geometry is retained for the three listed editable main-figure panels. Complete original slide layouts require the original artwork.
