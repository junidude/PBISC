"""Fit PBISC LoRA on matched reference bulk and raw single-cell counts, then save a merged inference bundle."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from safetensors.torch import save_file
import torch
from torch import nn

from pbisc.inference import PBISCPipeline
from pbisc.inference.bundle import gene_ids_sha256, sha256_file, verify_bundle
from pbisc_sdd.data import condition_with_measurement_context
from pbisc_sdd.model import ConditionalSBDDenoiser
from layers import add_lora, merge_lora
from support import read_support

MODEL = "junidude14/PBISC"
REVISION = "f9e173a6bf554436fd7932955c3af6987a283041"
VARIANT = "methods-6k-1x-e16-ema"
BASE_CHECKPOINT_SHA256 = "8c7cd0e83e2bc19fe03dfcbc084919a1e2f61be8cc8bc12f4caf543dfda91633"
CUDA_ALLOCATOR_GIB = 8


LOCAL_VARIANT = "local-6k-1x-e16-ema"
CLINICAL_PROFILE_SHA256 = "0a8e9a0ce0b82d136d3e439cbca6d6d61ed7f6b8a8f935cedd69d8c65fb15abd"
CORPUS_FINGERPRINT = "eeb609250457248225432b6df94573b26a8cad8ac743670b5ca43134fea7e007"
FULL_AXIS_SHA256 = "b788c27a88534c4891dead5a2d3a3b454a25875c33d9ffb1c5f0715249603b05"
PANEL_AXIS_SHA256 = "c77654524931c0590dc5b6e15ca80e9fa4d8dd367e31ccc89778e1ebb502cc31"


def validate_base(pipe, *, locally_pretrained):
    provenance = pipe.provenance
    if "adaptation" in provenance:
        raise ValueError("A LoRA-adapted model cannot be used as a pretrained base.")
    if not locally_pretrained:
        if (
            pipe.config["variant"] != VARIANT
            or provenance.get("source_checkpoint_sha256") != BASE_CHECKPOINT_SHA256
        ):
            raise ValueError("Training requires the original published 6K/1× EMA base checkpoint.")
        return
    # The public loader already checked the manifest, weights, shapes, dtype and panel-to-full-axis mapping.
    expected = {
        "release_status": "local-candidate",
        "publishable": False,
        "source_checkpoint_schema": "pbisc_sdd.checkpoint.ladder.v1",
        "weights": "ema",
        "training_epoch": 16,
        "training_profile_sha256": CLINICAL_PROFILE_SHA256,
        "corpus_fingerprint": CORPUS_FINGERPRINT,
    }
    for field, value in expected.items():
        if provenance.get(field) != value:
            raise ValueError(f"Incompatible local pretrained provenance field: {field}")
    model = {
        "condition_dim": 18006,
        "context_dim": 512,
        "dropout": 0.0,
        "hidden_dims": [1024, 1024, 512, 256],
        "max_time_period": 10000.0,
        "n_genes": 6000,
        "time_embedding_dim": 128,
    }
    diffusion = {
        "center_values": True,
        "clip_denoised": True,
        "cosine_offset": 0.008,
        "log_snr_clip": 20.0,
        "self_condition_probability": 0.5,
        "support_loss_weight": 1.0,
        "support_scale": 1.0,
        "value_loss_mode": "all_measured",
        "value_loss_weight": 1.0,
        "value_scale": 1.0,
    }
    if (
        pipe.config["variant"] != LOCAL_VARIANT
        or pipe.config["model_config"] != model
        or pipe.config["diffusion_config"] != diffusion
        or pipe.config["weights"] != "ema"
        or pipe.config["proportion_hint"] is not None
    ):
        raise ValueError("Expected the baseline 6K/1× EMA architecture and diffusion settings.")
    if (
        gene_ids_sha256(pipe.full_gene_ids) != FULL_AXIS_SHA256
        or gene_ids_sha256(pipe.gene_ids) != PANEL_AXIS_SHA256
    ):
        raise ValueError("Ordered input or output gene axis differs from the published 6K model.")


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def fit(pipe, support, steps, batch, seed):
    device = pipe.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # The native trainer initializes the denoiser on CPU before restoring its weights.
    # Recreate that RNG consumption before initializing A. The inference loader uses meta tensors.
    net = ConditionalSBDDenoiser(pipe.diffusion.denoiser.config)
    net.load_state_dict(pipe.diffusion.denoiser.state_dict(), strict=True, assign=True)
    pipe.diffusion.denoiser = net
    net.requires_grad_(False)
    layers = add_lora(net, 16, 16)
    params = {n: p for n, p in net.named_parameters() if p.requires_grad}
    if not all(n.endswith((".A", ".B")) for n in params):
        raise RuntimeError("Unexpected unfrozen parameter")
    ntrain = sum(p.numel() for p in params.values())
    if len(layers) != 22 or ntrain != 1296224:
        raise ValueError("Expected the paper’s 6K/1×, 22-layer LoRA topology.")
    ema = {n: p.detach().clone() for n, p in params.items()}
    optimizer = torch.optim.AdamW(params.values(), lr=0.0005, weight_decay=0.0)
    gen = torch.Generator(device=device).manual_seed(seed + 7)

    def tensor(x, dtype):
        return torch.as_tensor(x, dtype=dtype, device=device)

    e = support.external
    mask = tensor(e.output_availability_mask, torch.bool)
    cond = condition_with_measurement_context(
        tensor(e.base_conditions, torch.float32),
        tensor(e.bulk_measurement_fraction, torch.float32),
        mask,
    )
    pipe.diffusion.train()
    for step in range(1, steps + 1):
        rows, counts = support.batch(batch, rng)
        r = tensor(rows, torch.long)
        log = tensor(np.log1p(counts), torch.float32)
        for group in optimizer.param_groups:
            group["lr"] = 0.0005 * min(1.0, step / 200.0)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            loss = pipe.diffusion.training_loss(
                pipe.scaler.to_unit_tensor(log),
                cond[r],
                availability_mask=mask[r],
                active_target=log > 0,
                generator=gen,
            ).loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at update {step}")
        loss.backward()
        nn.utils.clip_grad_norm_(params.values(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for n, p in params.items():
                ema[n].lerp_(p.detach(), 1.0 - 0.999)
        if step == 1 or step % 250 == 0 or step == steps:
            print(f"update {step}/{steps} loss {loss.item():.6g}", flush=True)
    with torch.no_grad():
        for n, p in params.items():
            p.copy_(ema[n])
    adapter = {n: v.cpu().contiguous() for n, v in ema.items()}
    merge_lora(net)
    pipe.diffusion.eval()
    return adapter, {
        "rank": 16,
        "alpha": 16,
        "layers": layers,
        "n_trainable": ntrain,
        "optimizer": "AdamW",
        "lr": 0.0005,
        "weight_decay": 0.0,
        "warmup": 200,
        "clip_grad_norm": 5.0,
        "ema_decay": 0.999,
        "steps": steps,
        "batch_size": batch,
        "seed": seed,
        "last_training_loss": loss.item(),
        "support_pairs": len(support.sizes),
        "support_cells": int(support.sizes.sum()),
    }


def export(pipe, directory, adapter, run):
    directory.mkdir()
    bundle = directory / "model"
    bundle.mkdir()
    save_file(adapter, directory / "adapter.safetensors")
    run["adapter_sha256"] = sha256_file(directory / "adapter.safetensors")
    parent = pipe.bundle_path
    for name in [
        "conditioner.json",
        "value_scaler.json",
        "gene_panel.npz",
        "dataset_release.json",
        "config.json",
    ]:
        shutil.copyfile(parent / name, bundle / name)
        if sha256_file(bundle / name) != pipe.manifest["files"][name]["sha256"]:
            raise RuntimeError(f"Base bundle component changed after loading: {name}")
    run["output_variant"] = "support-lora-" + run["adapter_sha256"][:16]
    write_json(bundle / "config.json", dict(pipe.config, variant=run["output_variant"]))
    state = {
        n: p.detach().cpu().contiguous() for n, p in pipe.diffusion.denoiser.state_dict().items()
    }
    name = "model-00001-of-00001.safetensors"
    weights = bundle / name
    save_file(state, weights)
    index = {
        "metadata": {"total_size": sum(v.numel() * v.element_size() for v in state.values())},
        "weight_map": {k: name for k in state},
    }
    write_json(bundle / "model.safetensors.index.json", index)
    provenance = dict(pipe.provenance)
    provenance.update(
        source_checkpoint=name,
        source_checkpoint_size=weights.stat().st_size,
        source_checkpoint_sha256=sha256_file(weights),
        source_checkpoint_schema="pbisc.lora.merged.v1",
        publishable=False,
        release_status="local-candidate",
        local_data_manifest_sha256=sha256_file(bundle / "dataset_release.json"),
        data_revision=None,
        adaptation=run,
    )
    write_json(bundle / "provenance.json", provenance)
    manifest = {
        "schema_version": pipe.manifest["schema_version"],
        "files": {
            p.name: {"size": p.stat().st_size, "sha256": sha256_file(p)}
            for p in sorted(bundle.iterdir())
        },
    }
    write_json(bundle / "manifest.json", manifest)
    verify_bundle(bundle)
    write_json(directory / "training.json", run)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bulk", type=Path, required=True, help="prepared support-only condition NPZ")
    p.add_argument("--cells", type=Path, required=True, help="support-only raw single-cell H5AD")
    p.add_argument("--layer", help="raw count layer if counts are not in .X")
    p.add_argument("--output", type=Path, required=True, help="new output directory")
    parent = p.add_mutually_exclusive_group()
    parent.add_argument(
        "--model", default=MODEL, help="Hub repository or direct local copy of the published base"
    )
    parent.add_argument(
        "--local-pretrained-base",
        type=Path,
        help="explicit direct local 6K/1× EMA bundle from training/pretrain.py export",
    )
    p.add_argument(
        "--revision", help="immutable published Hub revision (defaults to the paper release)"
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="two updates with four cells per batch for a pipeline check",
    )
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a new output directory")
    if args.device == "cuda":
        from pbisc.device_policy import check_gpu_launch_policy

        check_gpu_launch_policy()
        # The paired trainer limits the PyTorch allocator before GPU model loading.
        device = torch.device("cuda", 0)
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, CUDA_ALLOCATOR_GIB * 2**30 / total), device
        )
    local = args.local_pretrained_base
    if local is not None and (args.revision is not None or not (local / "manifest.json").is_file()):
        p.error(
            "--local-pretrained-base requires a direct, existing local bundle and no --revision"
        )
    pipe = PBISCPipeline.from_pretrained(
        local if local is not None else args.model,
        revision=None if local is not None else (args.revision or REVISION),
        variant=LOCAL_VARIANT if local is not None else VARIANT,
        device=args.device,
    )
    validate_base(pipe, locally_pretrained=local is not None)
    a, b = sha256_file(args.bulk), sha256_file(args.cells)
    support = read_support(pipe, args.bulk, args.cells, args.layer)
    if a != sha256_file(args.bulk) or b != sha256_file(args.cells):
        raise RuntimeError("Support files changed during loading.")
    adapter, run = fit(pipe, support, 2 if args.smoke else 3000, 4 if args.smoke else 256, 20260927)
    run.update(
        schema="pbisc.support-lora.v1",
        mode="smoke" if args.smoke else "fixed_steps",
        base_variant=pipe.config["variant"],
        base_kind="locally-pretrained" if local is not None else "published-paper",
        cuda_allocator_limit_gib=CUDA_ALLOCATOR_GIB if args.device == "cuda" else None,
        base_manifest_sha256=pipe.manifest_sha256,
        base_checkpoint_sha256=pipe.provenance["source_checkpoint_sha256"],
        bulk_sha256=a,
        cells_sha256=b,
        cell_layer=args.layer or "X",
        device=str(pipe.device),
        torch_version=str(torch.__version__),
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".pbisc-lora-") as td:
        completed = Path(td) / "complete"
        export(pipe, completed, adapter, run)
        if args.output.exists():
            raise FileExistsError(args.output)
        completed.rename(args.output)
    print(args.output / "model")


if __name__ == "__main__":
    main()
