"""Explicit conversion of a trusted local training checkpoint to safe assets."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file

from .bundle import (
    BUNDLE_SCHEMA, CHECKPOINT_SCHEMAS, MANIFEST_SCHEMA, N_CANONICAL_GENES,
    dataset_gene_asset, gene_ids_sha256, json_value, read_json, sha256_file,
    validate_components, validate_state_shapes,
    verify_bundle, verify_tensor_finite, write_json,
)


def _gene_axis(path: Path) -> np.ndarray:
    """Read ordered canonical IDs; never sort or guess the order."""
    if path.suffix == ".parquet":
        values = pd.read_parquet(path, columns=["gene_id"])["gene_id"].to_numpy()
    elif path.suffix in {".csv", ".tsv"}:
        frame = pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",", dtype=str)
        values = frame["gene_id"].to_numpy()
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as payload:
            values = payload["full_gene_ids"] if "full_gene_ids" in payload else payload["gene_ids"]
    elif path.suffix == ".json":
        payload = read_json(path)
        values = payload.get("full_gene_ids", payload.get("gene_ids"))
    else:
        raise ValueError("gene panel must be parquet, csv, tsv, npz, or JSON with gene_ids")
    values = np.asarray(values)
    if values.shape != (N_CANONICAL_GENES,) or any(not isinstance(v, str) or not v for v in values):
        raise ValueError("gene panel must provide exactly 20,097 non-empty canonical gene IDs")
    return values.astype(np.str_)


def _trusted_local_load(path: Path) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except RuntimeError as error:
        if "mmap can only be used" not in str(error):
            raise
        # Old pickle serialization lacks mmap. Still CPU and explicitly trusted.
        payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint must contain a mapping")
    return payload


def _sampling_defaults(payload: Mapping[str, Any]) -> dict[str, Any]:
    defaults = {"steps": 50, "eta": 0.0, "active_logit_threshold": 0.0, "preview_cells": 256}
    experiment = payload.get("experiment_config", {})
    if isinstance(experiment, Mapping) and isinstance(experiment.get("sampling"), Mapping):
        defaults.update({k: experiment["sampling"][k] for k in defaults if k in experiment["sampling"]})
    return defaults


def _dataset_release(
    *, data_repo: str, data_revision: str | None, local_candidate: bool,
    data_manifest: str | Path | None,
) -> tuple[bytes, dict[str, Any], str, dict[str, Any]]:
    supplied = None if data_manifest is None else Path(data_manifest).expanduser().resolve(strict=True)
    if local_candidate:
        if supplied is None:
            raise ValueError("local candidates require the dataset release.json manifest")
        contents = supplied.read_bytes()
    else:
        from huggingface_hub import hf_hub_download
        downloaded = Path(hf_hub_download(repo_id=data_repo, filename="release.json",
                                         repo_type="dataset", revision=data_revision))
        contents = downloaded.read_bytes()
        if supplied is not None and supplied.read_bytes() != contents:
            raise ValueError("supplied dataset manifest differs from pinned Hub release.json")
    digest = hashlib.sha256(contents).hexdigest()
    release = json.loads(contents)
    if not isinstance(release, dict):
        raise ValueError("dataset release.json must contain an object")
    asset = dataset_gene_asset(release)
    if not local_candidate and release["complete"] is not True:
        raise ValueError("publishable export requires a complete pinned dataset release")
    return contents, release, digest, asset


def export_checkpoint(
    checkpoint: str | Path, output: str | Path, *, gene_panel: str | Path,
    trusted_local_checkpoint: bool = False, weights: str = "ema", variant: str,
    code_revision: str, data_revision: str | None = None, data_repo: str,
    local_candidate: bool = False, data_manifest: str | Path | None = None,
    max_shard_bytes: int = 1_000_000_000,
) -> Path:
    """Create an atomic bundle. Existing output directories are never overwritten.

    Only this opt-in converter reads pickle. Hub inference loads safetensors.
    Conversion preserves original tensor keys, validates shapes on meta tensors,
    and writes one shard at a time without instantiating a second real model.
    """
    if not trusted_local_checkpoint:
        raise ValueError("export requires trusted_local_checkpoint=True; pickle may execute code")
    if weights not in {"ema", "raw"}:
        raise ValueError("weights must be ema or raw")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", variant):
        raise ValueError("invalid model variant")
    if not re.fullmatch(r"[0-9a-f]{40}", code_revision):
        raise ValueError("code_revision must be an immutable 40-character Git commit")
    if local_candidate:
        if data_revision is not None or data_manifest is None:
            raise ValueError("local candidates require data_manifest and no data_revision")
    elif data_revision is None or not re.fullmatch(r"[0-9a-f]{40}", data_revision):
        raise ValueError("data_revision must be an immutable 40-character Hub commit")
    if not isinstance(data_repo, str) or not data_repo or data_repo.count("/") != 1:
        raise ValueError("data_repo must be a namespace/repository ID")
    if max_shard_bytes <= 0:
        raise ValueError("max_shard_bytes must be positive")
    source = Path(checkpoint).expanduser().resolve(strict=True)
    axis_path = Path(gene_panel).expanduser().resolve(strict=True)
    target = Path(output).expanduser().absolute()
    if target.exists():
        raise FileExistsError(f"refusing to replace existing model bundle: {target}")
    full_ids = _gene_axis(axis_path)
    before = source.stat()
    checkpoint_sha256 = sha256_file(source)
    axis_sha256 = sha256_file(axis_path)
    data_release_bytes, data_release, data_manifest_sha256, canonical_asset = _dataset_release(
        data_repo=data_repo, data_revision=data_revision, local_candidate=local_candidate,
        data_manifest=data_manifest,
    )
    if axis_sha256 != canonical_asset["sha256"] or axis_path.stat().st_size != canonical_asset["size_bytes"]:
        raise ValueError("supplied full gene panel does not match the dataset's canonical gene asset SHA256 and size")
    payload = _trusted_local_load(source)
    if payload.get("schema_version") not in CHECKPOINT_SCHEMAS:
        raise ValueError("unsupported PBISC diffusion checkpoint schema")
    required = {"model_config", "diffusion_config", "value_scaler", "model_state",
                "conditioner_state", "gene_positions", "gene_ids", "gene_symbols",
                "gene_measurement_coverage", "full_gene_measurement_coverage"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"checkpoint is not self-contained: missing {sorted(missing)}")
    if payload.get("corpus_fingerprint") != data_release["corpus_fingerprint"]:
        raise ValueError("checkpoint corpus_fingerprint differs from dataset release")
    state = payload["model_state"]
    if weights == "ema":
        ema = payload.get("ema_state")
        if not isinstance(ema, Mapping) or not isinstance(ema.get("model_state"), Mapping):
            raise ValueError("checkpoint has no EMA weights; select weights='raw' explicitly")
        state = ema["model_state"]
    if not isinstance(state, Mapping):
        raise ValueError("invalid model state")
    config = {
        "schema_version": BUNDLE_SCHEMA, "variant": variant,
        "n_input_genes": N_CANONICAL_GENES,
        "model_config": json_value(payload["model_config"]),
        "diffusion_config": json_value(payload["diffusion_config"]),
        "sampling": json_value(_sampling_defaults(payload)),
        "proportion_hint": json_value(payload.get("proportion_hint")),
        "weights": weights, "noise_device": "cpu",
        "output_units": {"generated_log1p": "log1p of generated count-scale values",
                         "generated_counts": "continuous generated count-scale values; not observed integer counts"},
    }
    panel = {
        "full_gene_ids": full_ids,
        "gene_ids": np.asarray(payload["gene_ids"], dtype=np.str_),
        "gene_symbols": np.asarray(payload["gene_symbols"], dtype=np.str_),
        "gene_positions": np.asarray(payload["gene_positions"]),
        "gene_measurement_coverage": np.asarray(payload["gene_measurement_coverage"], dtype=np.float32),
        "full_gene_measurement_coverage": np.asarray(payload["full_gene_measurement_coverage"], dtype=np.float32),
    }
    conditioner_state = json_value(payload["conditioner_state"])
    scaler_state = json_value(payload["value_scaler"])
    denoiser_config, _, _ = validate_components(config, panel, conditioner_state, scaler_state)
    validate_state_shapes(denoiser_config, state)
    provenance = {
        "schema_version": "pbisc.diffusion.provenance.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "code_revision": code_revision, "data_revision": data_revision, "data_repo": data_repo,
        "release_status": "local-candidate" if local_candidate else "revision-bound",
        "publishable": not local_candidate,
        "local_data_manifest_sha256": data_manifest_sha256 if local_candidate else None,
        "data_release_manifest_sha256": data_manifest_sha256,
        "canonical_gene_asset": canonical_asset,
        "full_gene_ids_sha256": gene_ids_sha256(full_ids),
        "dataset_complete_at_export": data_release["complete"],
        "dataset_manifest_corpus_fingerprint_validated": True,
        "source_checkpoint": source.name, "source_checkpoint_sha256": checkpoint_sha256,
        "source_checkpoint_size": before.st_size, "source_checkpoint_schema": payload["schema_version"],
        "source_gene_panel_sha256": axis_sha256,
        "corpus_fingerprint": str(payload.get("corpus_fingerprint", "")),
        "corpus_fingerprint_validated": False, "weights": weights,
        "epoch": json_value(payload.get("epoch")), "global_step": json_value(payload.get("global_step")),
        "epoch_index_zero_based": json_value(payload.get("epoch")),
        "epochs_completed": int(payload["epoch"]) + 1 if payload.get("epoch") is not None else None,
        "checkpoint_experiment_config": json_value(payload.get("experiment_config")),
        "torch_version": str(torch.__version__), "numpy_version": str(np.__version__),
    }
    # Release non-selected raw/EMA/optimizer storage before serializing shards.
    payload.clear()
    gc.collect()
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.tmp-", dir=target.parent))
    try:
        write_json(staging / "config.json", config)
        write_json(staging / "conditioner.json", conditioner_state)
        write_json(staging / "value_scaler.json", scaler_state)
        write_json(staging / "provenance.json", provenance)
        # Preserve the exact manifest snapshot whose bytes were validated above.
        (staging / "dataset_release.json").write_bytes(data_release_bytes)
        np.savez_compressed(staging / "gene_panel.npz", **panel)
        groups: list[list[str]] = []
        current: list[str] = []
        current_size = 0
        total_size = 0
        for name in sorted(state):
            tensor = state[name]
            if tensor.device.type != "cpu" or tensor.layout != torch.strided:
                raise ValueError(f"expected a dense CPU tensor: {name}")
            size = tensor.numel() * tensor.element_size()
            if current and current_size + size > max_shard_bytes:
                groups.append(current)
                current, current_size = [], 0
            current.append(name)
            current_size += size
            total_size += size
        if current:
            groups.append(current)
        weight_map: dict[str, str] = {}
        for index, keys in enumerate(groups, start=1):
            filename = f"model-{index:05d}-of-{len(groups):05d}.safetensors"
            tensors = {}
            for name in keys:
                tensor = state[name].detach().contiguous()
                verify_tensor_finite(name, tensor)
                # Clone within this shard so aliased checkpoint views remain safe.
                tensors[name] = tensor.clone()
                weight_map[name] = filename
            save_file(tensors, staging / filename, metadata={"format": "pt"})
            del tensors
        write_json(staging / "model.safetensors.index.json", {
            "metadata": {"total_size": total_size}, "weight_map": weight_map,
        })
        after = source.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise RuntimeError("source checkpoint changed during export")
        if sha256_file(axis_path) != axis_sha256:
            raise RuntimeError("canonical gene panel changed during export")
        files = {p.name: {"size": p.stat().st_size, "sha256": sha256_file(p)}
                 for p in sorted(staging.iterdir())}
        write_json(staging / "manifest.json", {"schema_version": MANIFEST_SCHEMA, "files": files})
        verify_bundle(staging)
        staging.rename(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target


def export_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a trusted local PBISC checkpoint as a safe release bundle")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gene-panel", required=True)
    parser.add_argument("--trusted-local-checkpoint", action="store_true", required=True)
    parser.add_argument("--weights", choices=["ema", "raw"], default="ema")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--data-revision")
    parser.add_argument("--data-repo", required=True)
    parser.add_argument("--local-candidate", action="store_true", help="local-only export pending a pinned dataset revision")
    parser.add_argument("--data-manifest", help="dataset release.json; required for a candidate and must match the pinned Hub manifest for publication")
    parser.add_argument("--max-shard-bytes", type=int, default=1_000_000_000)
    args = parser.parse_args(argv)
    path = export_checkpoint(**vars(args))
    print(path)
    return 0
