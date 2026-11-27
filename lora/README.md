# Fine-tune PBISC on paired reference samples

Start with the 6,000-gene pretrained weights and one measured bulk RNA-seq profile paired with raw single-cell RNA-seq counts from the same support sample. Training updates the denoiser’s low-rank matrices. The resulting model generates cells from a **new bulk sample** using the same inference command as the pretrained model.

From the repository root, install PBISC and the single-cell reader with `python -m pip install -e '.[lora]'`. The pretrained model download uses the pinned revision of `junidude14/PBISC` and requires Hugging Face access. `--model /path/to/variants/methods-6k-1x-e16-ema` uses the downloaded bundle directly.

## Train with your own pairs

1. Prepare `support_bulk.tsv` with Ensembl gene IDs and one measured bulk count column per support sample. Use the inference input guide for the table format. `target_assay_genes.txt` lists the genes measured in the support single-cell assay. Include measured genes with zero counts. Use support donors only.
2. Put the corresponding cells in `support_cells.h5ad`. Use raw nonnegative integer counts in `.X`, or pass `--layer counts` for a raw-count layer. `.var_names` must be unique Ensembl gene IDs. Each cell must have `obs['sample_id']` matching its bulk column and `obs['donor_id']` identifying the donor. The paired protocol uses one sample per distinct donor. The clinical benchmark used five pairs. For held-out evaluation, reserve test donors and their cells before preparing these inputs.
3. Prepare the support conditions, then run the fixed-step training recipe. The first command scales each bulk to approximately 3,869,603 counts on the full canonical input axis and sets `recipe_k=1000`. The training target remains the measured cell counts on the checkpoint panel. The pretrained scaler is applied to `log1p` counts, with explicit gene-availability masks.

```bash
python inference/prepare.py --bulk support_bulk.tsv --output-genes target_assay_genes.txt --output support.npz
python lora/train.py --bulk support.npz --cells support_cells.h5ad --output my_lora --device cuda
```

CPU execution uses `--device cpu`. On a managed GB10 host, launch the training command through `ml-run` after the required host preflight. The paired trainer limits the PyTorch CUDA allocator to 8 GiB (or the device capacity on a smaller GPU). The support NPZ can also provide per-sample measurement and output masks in the documented inference format. H5AD columns absent from the model panel are ignored; a missing model gene must be output-unavailable in every support sample. Nonzero counts at an unavailable coordinate are rejected.

## Use a base you pretrained locally

If you ran the clinical 6K/1× training profile yourself, export the completed epoch-16 EMA checkpoint before fitting the support pairs. The export reads a trusted checkpoint that you produced locally. Pass the resulting directory explicitly to LoRA:

```bash
python training/pretrain.py export --checkpoint runs/clinical-6k/checkpoint_epoch_016.pt --data-root data/pbisc --output-dir models/local-6k --trusted-local-checkpoint
python lora/train.py --local-pretrained-base models/local-6k --bulk support.npz --cells support_cells.h5ad --output my_local_lora --device cuda
```

The local export identifies the training profile, epoch, corpus and source checkpoint. LoRA verifies these fields, the denoiser and diffusion configuration, model weight shapes, and the exact order of the 20,097 input genes and 6,000 output genes. A fresh training run may produce a different checkpoint SHA; its actual SHA is recorded in `training.json`. The default command still selects the pinned paper checkpoint. Both paths require a pretrained base and reject previously fitted LoRA bundles. Use `my_local_lora/model` for inference after fitting.

## Generate cells with the fitted model

```bash
python inference/sample.py --model my_lora/model --conditions new_sample.npz --output generated.npz --device cpu
```

`my_lora/model/` is the complete, checksummed inference bundle. It records a distinct `support-lora-…` model variant and the identity of its pretrained parent. Use its directory directly for inference. `adapter.safetensors` separately contains the 44 final EMA A/B tensors. `training.json` records parent and input hashes, support size, seed, optimizer settings, and the selected training step. Each run requires a new output directory. The merged bundle is written only after training and file validation finish.

## Training recipe

The matched-sample LoRA comparison uses measured bulk conditioning. Each draw samples a reference pair uniformly and then a cell uniformly within the pair. The paired CPM calibration in Figure 3 is a separate comparator that keeps the model fixed and modifies the bulk input. In that comparator, both assays must measure a gene in every reference pair, and the mean measured-bulk and pseudobulk CPM must each be at least 1. Their pseudobulk-to-bulk ratio multiplies the target bulk CPM, with a factor of 1 for other genes, followed by rescaling to the same input depth.

| Setting | Paired clinical recipe |
|---|---|
| Base | 6K/1× epoch-16 EMA; model revision `f9e173a6bf554436fd7932955c3af6987a283041` |
| Updates | All 22 denoiser linear layers; rank 16, α 16, 1,296,224 trainable parameters; the base parameters and biases are frozen |
| Optimization | AdamW, learning rate 0.0005, weight decay 0, gradient norm clip 5, linear warm-up over 200 updates |
| Schedule | 3,000 updates, batch size 256 cells, seed 20260927; independent diffusion generator seed 20260934 |
| Selection | Final EMA of the adapter parameters with decay 0.999; no validation-pair selection |
| Readout | Inference applies 50 DDIM steps, Bernoulli support and ceiling of positive counts |

The [trainer](train.py) implements the paired clinical schedule, and the [adapter layers](layers.py) implement the trainable A/B matrices and the final merge. The rank sweep in Supplementary Figure 28 used a separate early-stopping protocol.

## Test the workflow on CPU

```bash
python lora/synthetic.py --output tiny_pairs
python lora/train.py --bulk tiny_pairs/support.npz --cells tiny_pairs/cells.h5ad --output tiny_model --smoke --device cpu
```

This example makes five synthetic pairs with four cells each. `--smoke` fits the released base model for two actual updates with four cells per batch. The CPU check verified that all 22 adapted weights changed and the saved merged tensors equalled the frozen weights plus the final EMA updates. An independent synthetic bulk then produced a nonnegative `int32` count matrix with two cells and 6,000 genes. The full 3,000-update clinical run was not repeated for this packaging test.
