# Training and resume

To reproduce the 6K/1× pretraining run from the November manuscript, use the [pretraining workflow](../training/README.md). To adapt pretrained weights using paired samples, use [LoRA training](../lora/README.md).

Install the `train` extra and restore the exact dataset revision in the release
lock. The portable profile references an unchanged original configuration by
hash and maps paths through `relocation.json`, preserving gene, split, recipe,
top-up, seed and corpus fingerprints.

## Validate a new location

```bash
pbisc train --config configs/training/paper-2k-allcell.json \
  --dataset-root /data/pbisc --output-dir /work/runs/paper-2k --prepare-only
```

`--output-dir` is required for release profiles to prevent writes to the original
research path. Prepare-only validates configuration/artifact bindings; it does
not prove complete counts are restored or execute training.

## Start the reference schedule

On the managed GB10 host:

```bash
ml-run pbisc train --config configs/training/paper-2k-allcell.json \
  --dataset-root /data/pbisc --output-dir /work/runs/paper-2k --stop-after-epoch 3
```

On other hardware, use its resource manager to invoke `pbisc train`. The original
profile uses CUDA, batch size 256, four workers and a sealed 16-slot All-K schedule.
Preserve them for the original exposure contract. An epoch is a schedule slot,
not a whole-corpus pass. Omit the stop option for the full schedule. Stable and
ladder trainers retain their separate accumulation/checkpoint semantics.

## Resume an exported trusted checkpoint

Download `training/paper-2k-e3/resume.pt` and verify its published SHA-256.
Initialize a new run with the checkpoint's required basename:

```bash
mkdir -p /work/runs/continued
cp ./models/training/paper-2k-e3/resume.pt /work/runs/continued/checkpoint_latest.pt
ml-run pbisc train --config configs/training/paper-2k-allcell.json \
  --dataset-root /data/pbisc --output-dir /work/runs/continued \
  --resume /work/runs/continued/checkpoint_latest.pt --stop-after-epoch 4
```

All-K resume uses the bounded runner and verifies newly executed epochs without
requiring historical worker proofs absent from the standalone checkpoint. It
retains optimizer, EMA, RNG, history and recipe position. Only documented paths
may relocate; numeric/model/data changes still fail validation. Load full PyTorch
resume files only from a trusted release. Inference safetensors cannot resume.

The original checkpoint used a development PyTorch build. CPU replay tests and
checkpoint configuration validation do not guarantee bit-identical CUDA
continuation under a different software stack.

## Preparation utilities

```bash
python -m pbisc.training.build_e2_index --help
python -m pbisc.training.build_allcell_topup --help
python -m pbisc.training.build_panel_ladder --help
```

For an existing release use its sealed index, recipes and train-only panel
instead of rebuilding with another seed or repartitioning donors.
