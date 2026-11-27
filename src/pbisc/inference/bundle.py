"""Checksummed, pickle-free diffusion release bundle format."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np
import torch

from pbisc_sdd.data import SparseValueScaler, subset_conditioner_from_state
from pbisc_sdd.diffusion import SparseDiffusionConfig
from pbisc_sdd.model import ConditionalSBDDenoiser, SparseDenoiserConfig

from ._sampling import EmbeddedAnnotationFreeConditioner

BUNDLE_SCHEMA = "pbisc.diffusion.bundle.v1"
MANIFEST_SCHEMA = "pbisc.diffusion.checksums.v1"
N_CANONICAL_GENES = 20_097
REQUIRED_FILES = {
    "config.json", "conditioner.json", "value_scaler.json", "gene_panel.npz",
    "provenance.json", "model.safetensors.index.json", "dataset_release.json",
}
CANONICAL_GENE_ASSET = "source/metadata/var.parquet"
CHECKPOINT_SCHEMAS = {
    "pbisc_sdd.checkpoint.ladder.v1", "pbisc_sdd.checkpoint.v5",
    "pbisc_sdd.checkpoint.v4",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gene_ids_sha256(ids: np.ndarray) -> str:
    """Stable digest of the complete ordered string axis, independent of NPZ."""
    encoded = json.dumps(np.asarray(ids).astype(str).tolist(), ensure_ascii=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def dataset_gene_asset(release: Mapping[str, Any]) -> dict[str, Any]:
    if release.get("schema_version") != "pbisc.dataset_release.v1":
        raise ValueError("unsupported dataset release.json schema")
    if type(release.get("complete")) is not bool:
        raise ValueError("dataset release must explicitly state complete=true or false")
    fingerprint = release.get("corpus_fingerprint")
    if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError("dataset release has no valid corpus_fingerprint")
    assets = release.get("assets")
    if not isinstance(assets, list):
        raise ValueError("dataset release assets must be a list")
    matches = [asset for asset in assets if isinstance(asset, dict) and asset.get("path") == CANONICAL_GENE_ASSET]
    if len(matches) != 1:
        raise ValueError("dataset release must contain exactly one canonical source/metadata/var.parquet asset")
    asset = matches[0]
    digest = asset.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("canonical gene asset has no valid SHA256")
    size = asset.get("size_bytes")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError("canonical gene asset has no valid size_bytes")
    return {"path": CANONICAL_GENE_ASSET, "sha256": digest, "size_bytes": size}


def json_value(value: Any) -> Any:
    """Convert small checkpoint metadata only; weights stay as tensors."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported release metadata type: {type(value).__name__}")


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(json_value(value), indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def _safe_filename(name: str) -> str:
    if not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError(f"invalid bundle file name: {name!r}")
    return name


def verify_bundle(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify every required asset before parsing any model weights.

    Hashes detect damaged assets. Authenticity relies on a trusted local bundle
    or an explicitly pinned Hub commit, not on the co-located manifest alone.
    """
    manifest = read_json(root / "manifest.json")
    if manifest.get("schema_version") != MANIFEST_SCHEMA:
        raise ValueError("unsupported release checksum manifest schema")
    files = manifest.get("files")
    if not isinstance(files, dict) or not REQUIRED_FILES.issubset(files):
        raise ValueError("checksum manifest omits required bundle files")
    for name, entry in files.items():
        _safe_filename(name)
        if name == "manifest.json" or not isinstance(entry, dict):
            raise ValueError("invalid checksum manifest entry")
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"missing bundle file: {name}")
        if path.stat().st_size != entry.get("size"):
            raise ValueError(f"bundle file size mismatch: {name}")
        expected_hash = entry.get("sha256", "")
        if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
            raise ValueError(f"invalid checksum for {name}")
        if sha256_file(path) != expected_hash:
            raise ValueError(f"bundle checksum mismatch: {name}")
    index = read_json(root / "model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("empty or invalid safetensors weight map")
    shards = set()
    for key, name in weight_map.items():
        if not isinstance(key, str) or not key:
            raise ValueError("invalid tensor name in weight map")
        _safe_filename(name)
        if not name.endswith(".safetensors") or name not in files:
            raise ValueError("safetensors shard is missing from checksum manifest")
        shards.add(name)
    if set(files) != REQUIRED_FILES | shards:
        raise ValueError("checksum manifest must exactly cover bundle assets")
    # Unlisted model assets are rejected instead of silently taking precedence.
    asset_files = {p.name for p in root.iterdir() if p.is_file() and
                   (p.suffix in {".safetensors", ".npz", ".pt", ".bin"} or p.name in REQUIRED_FILES)}
    if asset_files != REQUIRED_FILES | shards:
        raise ValueError("bundle contains unlisted or unsupported model assets")
    return manifest, index


def validate_provenance(provenance: Mapping[str, Any], config: Mapping[str, Any]) -> None:
    if provenance.get("schema_version") != "pbisc.diffusion.provenance.v1":
        raise ValueError("unsupported model provenance schema")
    for name, width in (("code_revision", 40), ("source_checkpoint_sha256", 64),
                        ("source_gene_panel_sha256", 64), ("data_release_manifest_sha256", 64),
                        ("full_gene_ids_sha256", 64)):
        value = provenance.get(name)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{" + str(width) + r"}", value):
            raise ValueError(f"invalid provenance {name}")
    if provenance.get("weights") != config.get("weights") or config.get("weights") not in {"ema", "raw"}:
        raise ValueError("model and provenance weight selection differ")
    status = provenance.get("release_status")
    if status == "local-candidate":
        digest = provenance.get("local_data_manifest_sha256")
        if (provenance.get("publishable") is not False or provenance.get("data_revision") is not None or
                not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise ValueError("invalid local candidate provenance")
    elif status == "revision-bound":
        revision = provenance.get("data_revision")
        if provenance.get("publishable") is not True or not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("published model lacks a pinned dataset revision")
    else:
        raise ValueError("unsupported release status")


def validate_dataset_binding(root: Path, provenance: Mapping[str, Any], full_gene_ids: np.ndarray) -> None:
    release_path = root / "dataset_release.json"
    digest = sha256_file(release_path)
    if digest != provenance.get("data_release_manifest_sha256"):
        raise ValueError("dataset release manifest hash differs from model provenance")
    release = read_json(release_path)
    asset = dataset_gene_asset(release)
    if provenance.get("canonical_gene_asset") != asset or provenance.get("source_gene_panel_sha256") != asset["sha256"]:
        raise ValueError("canonical gene asset differs from dataset release or source panel")
    if provenance.get("corpus_fingerprint") != release["corpus_fingerprint"]:
        raise ValueError("checkpoint corpus_fingerprint differs from dataset release")
    if provenance.get("dataset_manifest_corpus_fingerprint_validated") is not True:
        raise ValueError("checkpoint-to-dataset manifest binding is not validated")
    if provenance.get("dataset_complete_at_export") is not release["complete"]:
        raise ValueError("dataset completeness differs from model provenance")
    if provenance.get("publishable") is True and release["complete"] is not True:
        raise ValueError("published model dataset release is incomplete")
    if provenance.get("release_status") == "local-candidate" and provenance.get("local_data_manifest_sha256") != digest:
        raise ValueError("local candidate dataset manifest hash differs")
    if gene_ids_sha256(full_gene_ids) != provenance.get("full_gene_ids_sha256"):
        raise ValueError("full input gene axis differs from its dataset-bound export digest")


def model_config(config: Mapping[str, Any]) -> SparseDenoiserConfig:
    values = dict(config)
    values["hidden_dims"] = tuple(values["hidden_dims"])
    return SparseDenoiserConfig(**values)


def _strings(value: Any, name: str, size: int) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != (size,) or array.dtype.kind not in "US":
        raise ValueError(f"{name} must contain {size} strings")
    result = array.astype(np.str_)
    if np.any(np.char.str_len(result) == 0):
        raise ValueError(f"{name} contains an empty identifier")
    return result


def validate_components(
    config: Mapping[str, Any], panel: Mapping[str, Any],
    conditioner_state: Mapping[str, Any], scaler_state: Mapping[str, Any],
) -> tuple[SparseDenoiserConfig, Any, SparseValueScaler]:
    if config.get("schema_version") != BUNDLE_SCHEMA:
        raise ValueError("unsupported PBISC diffusion bundle schema")
    if config.get("n_input_genes") != N_CANONICAL_GENES:
        raise ValueError("release bundles require the full 20,097-gene input axis")
    denoiser_config = model_config(config["model_config"])
    SparseDiffusionConfig(**config["diffusion_config"])
    n_genes = denoiser_config.n_genes
    full_ids = _strings(panel["full_gene_ids"], "full_gene_ids", N_CANONICAL_GENES)
    if np.unique(full_ids).size != N_CANONICAL_GENES:
        raise ValueError("full input gene IDs must be unique")
    ids = _strings(panel["gene_ids"], "gene_ids", n_genes)
    _strings(panel["gene_symbols"], "gene_symbols", n_genes)
    positions = np.asarray(panel["gene_positions"])
    if (positions.shape != (n_genes,) or positions.dtype.kind not in "iu" or
            np.any(positions < 0) or np.any(positions >= N_CANONICAL_GENES) or
            np.unique(positions).size != n_genes):
        raise ValueError("gene_positions must be unique integer indices in the full axis")
    if not np.array_equal(full_ids[positions], ids):
        raise ValueError("output gene IDs differ from their positions in the full input axis")
    for name, width in (("gene_measurement_coverage", n_genes),
                        ("full_gene_measurement_coverage", N_CANONICAL_GENES)):
        coverage = np.asarray(panel[name])
        if coverage.shape != (width,) or not np.isfinite(coverage).all() or np.any((coverage < 0) | (coverage > 1)):
            raise ValueError(f"{name} must have finite values in [0, 1]")
    if not np.array_equal(np.asarray(panel["full_gene_measurement_coverage"])[positions],
                          panel["gene_measurement_coverage"]):
        raise ValueError("selected and full gene measurement coverage differ")
    full_state = conditioner_state.get("full_conditioner_state")
    if not isinstance(full_state, Mapping) or full_state.get("n_genes") != N_CANONICAL_GENES:
        raise ValueError("conditioner does not cover the full 20,097-gene input axis")
    if (full_state.get("condition_mode") != "bio_bulk_depth" or
            full_state.get("dim") != N_CANONICAL_GENES + 6):
        raise ValueError("unsupported full conditioner feature layout")
    if float(full_state.get("eps", 1.0e-6)) != 1.0e-6 or float(full_state.get("clip_z", 8.0)) != 8.0:
        raise ValueError("release conditioner requires canonical eps=1e-6 and clip_z=8")
    conditioner = subset_conditioner_from_state(
        EmbeddedAnnotationFreeConditioner, state=conditioner_state, panel_positions=positions,
    )
    hint = config.get("proportion_hint")
    hint_dim = 0
    if hint is not None:
        if not isinstance(hint, dict) or not isinstance(hint.get("labels"), list):
            raise ValueError("invalid proportion hint contract")
        labels = hint["labels"]
        if not labels or len(set(labels)) != len(labels) or any(not isinstance(v, str) or not v for v in labels):
            raise ValueError("invalid proportion hint labels")
        hint_dim = len(labels)
        if hint.get("dim", hint_dim) != hint_dim:
            raise ValueError("proportion hint dimension mismatch")
    if denoiser_config.condition_dim != conditioner.dim + 2 * n_genes + hint_dim:
        raise ValueError("conditioner, measurement context, and model dimensions differ")
    sampling = config["sampling"]
    if int(sampling["steps"]) <= 0 or float(sampling["eta"]) != 0.0 or not np.isfinite(sampling["active_logit_threshold"]):
        raise ValueError("invalid deterministic DDIM defaults")
    return denoiser_config, conditioner, SparseValueScaler.from_state_dict(scaler_state)


def validate_state_shapes(config: SparseDenoiserConfig, state: Mapping[str, torch.Tensor]) -> None:
    # The meta device constructs only shapes, without allocating real model weights.
    with torch.device("meta"):
        expected = ConditionalSBDDenoiser(config).state_dict()
    if set(expected) != set(state):
        raise ValueError(f"model state keys differ: missing={sorted(set(expected) - set(state))}, "
                         f"extra={sorted(set(state) - set(expected))}")
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != tuple(expected[name].shape):
            raise ValueError(f"invalid tensor shape: {name}")
        if tensor.dtype != expected[name].dtype:
            raise ValueError(f"invalid tensor dtype: {name}")


def verify_tensor_finite(name: str, tensor: torch.Tensor) -> None:
    if not tensor.is_floating_point():
        return
    # Bound temporary memory even when a single tensor is multiple GiB.
    flat = tensor.reshape(-1)
    for start in range(0, flat.numel(), 1_048_576):
        if not bool(torch.isfinite(flat[start:start + 1_048_576]).all()):
            raise ValueError(f"model tensor contains non-finite values: {name}")
