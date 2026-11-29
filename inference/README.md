# Generate single cells from bulk RNA-seq

Start with the pretrained 6,000-gene PBiSC model for a new bulk sample. For a study with paired references, [fit a LoRA model](../lora/README.md) first and use its merged bundle here. Sampling uses 50 DDIM steps, independent initial noise per cell, Bernoulli detection support, the assay availability mask and upward rounding of positive counts.

## Run the two-cell example on CPU

From the repository root, install the package with `python -m pip install -e .`. Sign in with `hf auth login` and accept the [model access conditions](https://huggingface.co/junidude14/PBISC). This command downloads one synthetic bulk input and the pretrained 6K model at the [fixed release revision](https://huggingface.co/junidude14/PBISC/tree/f9e173a6bf554436fd7932955c3af6987a283041/methods-20261123).

```bash
python inference/sample.py --example --output outputs/example.npz
```

The example requests two cells. Clinical inputs prepared below default to 4,000 cells per sample. `--cells-per-bulk N` explicitly sets the number for each sample. The default seed is 20260928 and the batch size is 32. The base model uses the original row-index seeds. The two deployed clinical variants automatically use the paper’s sample-ID seed rule, so an input keeps its random draws when the order changes. Use `--cohort your_study` with a new adapted model for that same rule. Keep sample IDs and the cohort token stable across runs. The count writer streams batches into a new NPZ. Use a new output path for each run.

## Supply your own bulk counts

Use a tab-separated table of non-negative **linear-scale counts**, with unversioned Ensembl gene IDs in rows and unique sample IDs in columns. Include all genes measured by the bulk assay, including measured zeros. For example:

```text
gene_id	sample_A	sample_B
ENSG00000141510	72	15
ENSG00000146648	0	31
```

Provide a target assay gene list if you know which genes the output assay measures (one Ensembl ID per line). Omitting it enables all modeled output genes. Input measurement and desired output availability are distinct. For assays with different gene coverage in each sample, supply the sample-specific masks in a [prepared NPZ](../docs/INFERENCE.md#external-condition-npz) or prepare separate tables.

```bash
python inference/prepare.py --bulk bulk_counts.tsv --output-genes target_assay_genes.txt --output outputs/conditions.npz
python inference/sample.py --conditions outputs/conditions.npz --output outputs/cells.npz
```

Preparation aligns by ID to the 20,097-gene input axis, counts matched input genes, zero-fills unmeasured coordinates, and rescales each sample's matched count total to 1,000 × 3,869.603120208939. This is the clinical input-depth convention. The SLE pseudobulk benchmark used the observed recipe size and 1,500 generated cells per donor. A prepared condition file can carry its own depth, masks, recipe size and output cell counts.

Use the same sampler with your merged LoRA directory:

```bash
python inference/sample.py --model outputs/my_merged_bundle --conditions outputs/conditions.npz --output outputs/adapted_cells.npz
```

The published clinical models use `--variant clinical-sepsis-draw1` or `--variant clinical-covid-draw1`. Use `--gene-panel path/to/gene_panel.npz` during preparation for a local model with a different target panel. Choosing `--device cuda` runs on a GPU. On a managed GB10 host, run GPU work using the [guarded launcher](../ops/gb10/README.md).

## Read the result

```python
import numpy as np

with np.load("outputs/example.npz", allow_pickle=False) as result:
    counts = result["counts"]                    # cells × genes, int32
    genes = result["gene_ids"]                   # model output order
    cell_samples = result["sample_ids"][result["bulk_index"]]
    print(counts.shape, cell_samples[:2])
```

The output records the seed, sampling steps, support/count rules and hashes identifying the condition and model bundle. For large runs, handle one input sample at a time or extract `counts.npy` to disk and read it with NumPy's memory-mapped mode.
