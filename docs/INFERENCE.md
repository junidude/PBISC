# Inference contract

For the manuscript’s 6K integer-count sampler, bulk table preparation and cohort-adapted models, start with the [inference workflow](../inference/README.md). This document describes the original package-level inference contract.

Load a direct local bundle directory or the model repository root. For HF use
an immutable 40-character model commit SHA. A repository release index chooses
the default variant; an explicit variant selects `variants/<variant>/`.

```python
from pbisc import PBISCPipeline
pipe = PBISCPipeline.from_pretrained(
    "junidude14/PBISC", revision="MODEL_COMMIT_SHA", device="cpu"
)
```

Replace the placeholder with the published revision in the release lock.
Local candidates load from local paths, but are rejected through the HF loader
until their dataset revision is bound. No remote Python code or pickle is
executed by the inference bundle loader.

The bundle contains safetensors weights, model/diffusion/sampling settings,
train-fitted conditioner statistics, scaling, complete input/output gene axes,
measurement coverage, exact dataset manifest and hashes. Its canonical gene
asset and corpus fingerprint must match the bound dataset. Do not substitute
another panel with coincidentally matching selected output genes.

## External condition NPZ

Use NumPy NPZ arrays with `allow_pickle=False` compatibility:

- `gene_ids`: all 20,097 canonical IDs in exact training order.
- `bulk_counts`: nonnegative finite values with shape `[n_bulk, 20097]`, or the
  supported `bulk_log1p` representation. Supply one clear representation.
- `bulk_measurement_fraction`: `[n_bulk, 20097]` values in `[0, 1]` describing
  bulk measurement coverage.
- `output_availability_mask`: `[n_bulk, 20097]` binary assay availability for
  generated cells. It is distinct from bulk measurement fraction.
- `recipe_k`: positive cells-per-bulk conditioning values, one per bulk.
- `cells_per_bulk`: requested output cells, one per bulk (optional CLI fallback).
- `sample_ids`: optional string IDs for traceable outputs.

Full-axis order is checked, including genes outside the output panel, because
normalization and scalar features use the complete bulk. Preserve source units;
do not relabel TPM/fractional normalized input as observed integer counts.
Applying a model trained on another assay/scale requires explicit preprocessing
and evaluation. The sampler cannot infer those decisions from a gene vector.

## Sampling

The reference uses 50 deterministic DDIM steps, `eta=0`, and the stored support
threshold. Initial noise is generated on CPU with explicit per-cell seeds.
Identical noise does not promise bitwise identity across devices/PyTorch builds.
`--override-cells-per-bulk` explicitly overrides values already stored in NPZ;
`--cells-per-bulk` is only a fallback when the input omits them.

`pipe.save_sample("generated.npz", output)` preserves arrays and writes JSON
metadata. Generated `counts` are continuous model predictions after inverse
scaling, not measured raw integer counts. Availability masks and model/data
provenance remain attached to the outputs.

## Trusted-local conversion

`pbisc export-model --help` describes the exporter. Conversion requires the
explicit `--trusted-local-checkpoint` flag. Exporting a published model binds
the supplied full gene-panel file to the canonical asset in the pinned HF
dataset manifest. The checkpoint corpus fingerprint must also match.

Before remote publication, use `--local-candidate --data-manifest release.json`.
This records a real local manifest digest and never invents a remote revision.
Candidates must be re-exported with the final dataset revision before upload.
