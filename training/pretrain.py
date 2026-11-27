#!/usr/bin/env python3
"""Prepare and train the 6K, 1× PBISC base model used in the clinical analyses."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parent
PROFILE = SOURCE / "configs/training/6k-x1.json"
DATA_LOCK = SOURCE / "manifests/dataset.lock.json"
# These files bind the original training settings and the content-addressed corpus.
PROFILE_SHA = "2bfbf7cfc8970dcd7aa3e1dc3c76a3180a717605d6de484499574d47c527c663"
LOCK_SHA = "d37dff04a83858ca2c4140d5317ef94a4804de1400833eac9242707d7a267ba3"
RUN_CONFIG_SHA = "0a8e9a0ce0b82d136d3e439cbca6d6d61ed7f6b8a8f935cedd69d8c65fb15abd"
EXAMPLE_SHARD = (
    "005_A_collection_dde06e0f-ab3b-46be-96a2-a8082383c4_OneK1K_Yazar_et_al._"
    "single-cell_eQTL_mapping__a3f5651f-cd1a-4d26-8165-74964b79b4f2__"
    "part_001__59986fa62e5d__strict_overlay"
)


def bound_json(path: Path, expected: str) -> dict:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"File differs from the released 6K training recipe: {path.name}")
    return json.loads(data)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("profile", help="Print the original model, optimizer and data bindings")
    for name, help_text in (
        ("plan", "Report download size and available disk space"),
        ("download", "Download, restore and hash-check the pinned training inputs"),
        ("verify", "Rehash the restored training inputs"),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--data-root", required=True)
        if name != "verify":
            sub.add_argument("--cache-dir", required=True)
        scope = sub.add_mutually_exclusive_group()
        scope.add_argument("--shard-id", action="append", help="Only restore/check the given shard(s)")
        scope.add_argument("--example-shard", action="store_true", help="Check one small real count shard")
    for name, help_text in (
        ("prepare", "Validate the training config and pinned metadata without using a GPU"),
        ("train", "Train from scratch on a verified complete corpus"),
        ("resume", "Continue from this run's latest epoch checkpoint"),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--data-root", required=True)
        sub.add_argument("--output-dir", required=True)
        if name != "prepare":
            sub.add_argument("--stop-after-epoch", type=int, choices=range(1, 17), metavar="1..16")
    sub = commands.add_parser("export", help="Convert this recipe's completed native checkpoint to a local EMA inference bundle")
    sub.add_argument("--checkpoint", required=True, type=Path)
    sub.add_argument("--data-root", required=True, type=Path, help="Restored corpus root containing the pinned manifest and gene axes")
    sub.add_argument("--output-dir", required=True, type=Path, help="New directory for the safetensors model")
    sub.add_argument("--trusted-local-checkpoint", required=True, action="store_true",
                     help="Confirm this PyTorch pickle is a trusted training output")
    sub = commands.add_parser("smoke", help="Test optimizer, EMA and resume on a tiny CPU example")
    sub.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    profile = bound_json(PROFILE, PROFILE_SHA)
    run = bound_json(PROFILE.parent / profile["original_config"], RUN_CONFIG_SHA)
    dataset = bound_json(DATA_LOCK, LOCK_SHA)
    if args.command == "profile":
        print(json.dumps({
            "experiment": run["experiment_id"], "original_config_sha256": RUN_CONFIG_SHA,
            "dataset": dataset["repo_id"], "dataset_revision": dataset["revision"],
            "corpus_fingerprint": dataset["corpus_fingerprint"], "shards": dataset["count_shards"],
            "genes": run["data"]["n_genes"], "panel_sha256": run["data"]["gene_positions_sha256"],
            "model": run["model"], "diffusion": run["diffusion"], "training": run["training"],
        }, indent=2))
        return 0

    if args.command == "export":
        from export_bundle import export_ema
        export_ema(args.checkpoint, args.data_root, args.output_dir, run, RUN_CONFIG_SHA, dataset)
        return 0

    # Prefer the code in this checkout when another PBISC installation is on the host.
    sys.path.insert(0, str(SOURCE.parent / "src"))

    if args.command in {"plan", "download", "verify"}:
        from dataset import main as data_main
        forwarded = [args.command, "--data-root", args.data_root]
        if args.command != "verify":
            forwarded += ["--cache-dir", args.cache_dir]
        for shard_id in ([EXAMPLE_SHARD] if args.example_shard else (args.shard_id or [])):
            forwarded += ["--shard-id", shard_id]
        return data_main(forwarded)
    if args.command == "smoke":
        from smoke import main as smoke_main
        return smoke_main(["--device", "cpu", "--output-dir", args.output_dir])
    if args.command != 'prepare':
        from dataset import assert_training_ready
        from pbisc.device_policy import check_gpu_launch_policy
        assert_training_ready(Path(args.data_root))
        check_gpu_launch_policy()
    from pbisc.training import main as train_main
    forwarded = ["--config", str(PROFILE), "--dataset-root", args.data_root,
                 "--output-dir", args.output_dir]
    if args.command == "resume":
        checkpoint = Path(args.output_dir).expanduser().resolve() / "checkpoint_latest.pt"
        if not checkpoint.is_file():
            parser.error(f"Resume requires the existing run checkpoint at {checkpoint}")
        forwarded += ["--resume", str(checkpoint)]
    if args.command != "prepare" and args.stop_after_epoch is not None:
        forwarded += ["--stop-after-epoch", str(args.stop_after_epoch)]
    if args.command == 'prepare':
        forwarded.append('--prepare-only')
    return train_main(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
