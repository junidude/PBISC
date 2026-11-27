# Pretrain the 6K PBISC model

This workflow trains the base model used for the paired and bulk-only clinical analyses. The original run used 6,000 output genes, a 512-dimensional conditioning representation, widths 1,024–1,024–512–256 in the descending trunk, a batch of 256, AdamW with learning rate 0.0002, BF16 and seed 20260627. All 16 schedule slots include within-sample pseudobulk recipes and explicit top-up cells. The completed reference reached 764,249 optimizer updates. A LoRA fit to a paired cohort is a separate step.

The [training profile](configs/training/6k-x1.json) maps the archived config to local paths. Its [dataset lock](manifests/dataset.lock.json) pins the corpus, panel, frozen conditioner, split metadata, recipe schedule and count checksums. The published [6K training checkpoint](https://huggingface.co/junidude14/PBISC/blob/methods-20261123/training/floor01_20260923/6k/checkpoint_epoch_016.pt) has SHA-256 `8c7cd0e83e2bc19fe03dfcbc084919a1e2f61be8cc8bc12f4caf543dfda91633`. It has completed all 16 epochs. Re-running the workflow on another PyTorch build or GPU can change floating-point results.

## Install

From the checkout root, use a fresh Python 3.11 environment on Linux. The following installs the single-GPU H100 environment. For CPU-only preparation and validation, use the CPU PyTorch index and `requirements-cpu.txt` in place of the CUDA index and requirements file.

```bash
python3.11 -m venv .venv-training
source .venv-training/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r training/requirements-h100.txt
python training/pretrain.py profile
```

## Restore or verify the training inputs

The data command reads the [pinned HF release](https://huggingface.co/datasets/junidude14/PBISC-data/tree/bfe88d1ff4cc1869946cdb7afda11f7927424ae5) and downloads only the assets selected by the training lock. Use separate paths for the transfer cache and restored corpus. The complete download requires approximately 111.5 GB of cache and 111.3 GB for restored files, plus space for checkpoints. The plan reports the required space per filesystem.

```bash
python training/pretrain.py plan --data-root data/pbisc --cache-dir cache/pbisc
python training/pretrain.py download --data-root data/pbisc --cache-dir cache/pbisc
python training/pretrain.py verify --data-root data/pbisc
python training/pretrain.py prepare --data-root data/pbisc --output-dir runs/clinical-6k
```

For an existing complete restored training root, start with `verify` then `prepare`. The full verifier checks hashes of the restored CSR components, metadata, conditioner, panel bindings and top-up IDs before training. `prepare` writes the materialized input config next to the output directory and checks the metadata bindings. To test transport with one small real shard, use a separate directory and pass `--example-shard` to `download` and `verify`. Such a restore reports `SUBSET_READY`. The full trainer requires `TRAIN_READY` for all 432 shards.

## Start and resume

On an allocated single H100, start a fresh output directory with this command. On the managed GB10 host run the three host guard checks and place the training or resume command inside `ml-run`.

```bash
export PBISC_SDD_FAST_ROWS=4 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python training/pretrain.py train --data-root data/pbisc --output-dir runs/clinical-6k
```

To run an initial segment deliberately, add `--stop-after-epoch 1` to the fresh command. To continue that segment or recover a stopped run after a completed epoch, use the same output directory, verified data root and original settings. The trainer loads its own `checkpoint_latest.pt`, validates the saved config and restores the optimizer, EMA, RNG state and prior history. The target defaults to epoch 16. Supply a higher `--stop-after-epoch` to bound the next segment.

```bash
python training/pretrain.py resume --data-root data/pbisc --output-dir runs/clinical-6k
```

An inference safetensors bundle contains the EMA denoiser and fitted preprocessing for inference. A same-run resume needs the native epoch checkpoint and matching run directory.

## CPU check

```bash
python training/pretrain.py smoke --output-dir checks/pretraining-smoke
```

This uses 32 synthetic genes. It takes two optimizer steps and reloads the saved state to replay the second step, checking equality of the loss, learned parameters and EMA. It also checks that generated values are finite and unavailable genes stay zero. This check covers the training and resume primitives. The full 6K schedule requires the complete corpus and a GPU.

## Use freshly pretrained weights for inference or paired LoRA

The trainer writes native PyTorch checkpoints with optimizer, RNG and EMA state. Convert the completed epoch-16 checkpoint to a local safetensors bundle before sampling or adapting it. This CPU export reads the original fitted conditioner and scaler from the checkpoint and verifies the pinned training manifest, full gene IDs, 6K panel coordinates and training recipe. Only load a native checkpoint you trust. Install the safe-export dependency `python -m pip install 'safetensors>=0.7,<1'` in the training environment.

```bash
python training/pretrain.py export --checkpoint runs/clinical-6k/checkpoint_epoch_016.pt \
  --data-root data/pbisc --output-dir models/local-6k --trusted-local-checkpoint
python inference/sample.py --model models/local-6k --conditions outputs/conditions.npz --output outputs/local-cells.npz
python lora/train.py --local-pretrained-base models/local-6k --bulk outputs/support.npz \
  --cells support_cells.h5ad --output outputs/local-lora
```

The exported directory identifies itself as `local-6k-1x-e16-ema` and records its own source checkpoint digest. Use the [inference guide](../inference/README.md) for condition preparation and the [LoRA guide](../lora/README.md) for paired input formats and dependencies.

For the 7K, 8K and 10K panel and width experiments, see the [companion pretraining matrix runbook](https://github.com/junidude/PBISC-pretrain/blob/ed93db4e173893ee8c7ebbc38d54da81e1710f85/docs/MATRIX.md) (repository access required).
