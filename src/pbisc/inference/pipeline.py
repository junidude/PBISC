"""Public, data-independent diffusion inference API."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from safetensors import safe_open
import torch

from pbisc_sdd.diffusion import SparseDataDiffusion, SparseDiffusionConfig
from pbisc_sdd.experiment import load_external_bulk_conditions, save_preview
from pbisc_sdd.model import ConditionalSBDDenoiser
from pbisc_sdd.proportion_hint import load_hint_csv

from ._sampling import generate_external_bulks_cpu_noise, verify_output_contract
from .bundle import (
    BUNDLE_SCHEMA, read_json, sha256_file, validate_components,
    validate_dataset_binding, validate_provenance, validate_state_shapes, verify_bundle, verify_tensor_finite,
)


def _safe_variant(variant: str) -> str:
    if not isinstance(variant, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", variant):
        raise ValueError("variant must be a single safe directory name")
    return variant


def _release_variant(root: Path, variant: str | None) -> tuple[str, str | None]:
    release_path = root / "release.json"
    if not release_path.is_file():
        if variant is None:
            raise ValueError("model repository has no release.json default_variant; legacy models require an explicit variant or a direct bundle directory")
        return _safe_variant(variant), None
    release = read_json(release_path)
    if release.get("schema_version") != "pbisc.model_release.v1":
        raise ValueError("unsupported model release.json schema")
    selected = release.get("default_variant") if variant is None else variant
    if selected is None:
        raise ValueError("model release.json has no default_variant; pass variant explicitly")
    selected = _safe_variant(selected)
    variants = release.get("variants")
    if not isinstance(variants, dict) or selected not in variants:
        raise ValueError(f"variant is not listed in model release.json: {selected}")
    entry = variants[selected]
    if not isinstance(entry, dict) or entry.get("path") != f"variants/{selected}":
        raise ValueError("model release variant path must be variants/<variant>")
    digest = entry.get("manifest_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("model release variant requires a manifest_sha256 digest")
    return selected, digest


def _verify_release_manifest(bundle: Path, digest: str | None) -> None:
    if digest is not None and sha256_file(bundle / "manifest.json") != digest:
        raise ValueError("bundle manifest checksum differs from model release.json")


def _bundle_path(path_or_repo: str | Path, revision: str | None, variant: str | None) -> tuple[Path, str | None]:
    if variant is not None:
        _safe_variant(variant)
    path = Path(path_or_repo).expanduser()
    if path.is_dir():
        root = path.resolve()
        if (root / "manifest.json").is_file():
            return root, variant
        selected, digest = _release_variant(root, variant)
        bundle = root / "variants" / selected
        _verify_release_manifest(bundle, digest)
        return bundle, selected
    if path.exists() or isinstance(path_or_repo, Path) or str(path_or_repo).startswith(("/", "./", "../", "~")):
        raise FileNotFoundError(f"local model bundle directory not found: {path}")
    if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Hub models require revision=<immutable 40-character commit hash>")
    from huggingface_hub import snapshot_download
    metadata_root = Path(snapshot_download(
        repo_id=str(path_or_repo), revision=revision, repo_type="model",
        allow_patterns=["release.json"],
    ))
    selected, digest = _release_variant(metadata_root, variant)
    prefix = f"variants/{selected}/"
    root = Path(snapshot_download(
        repo_id=str(path_or_repo), revision=revision, repo_type="model",
        allow_patterns=[prefix + "*.json", prefix + "*.npz", prefix + "*.safetensors"],
    ))
    bundle = root / "variants" / selected
    _verify_release_manifest(bundle, digest)
    return bundle, selected


class PBISCPipeline:
    """Generate single-cell expression from canonical bulk-condition NPZ files.

    Input always carries all 20,097 ordered gene IDs, bulk measurements, and
    distinct measurement/output masks. Output retains the selected gene panel.
    The weights are only read from safetensors after full checksum validation.
    """

    @classmethod
    def from_pretrained(
        cls, path_or_repo: str | Path, *, revision: str | None = None,
        variant: str | None = None, device: str | torch.device = "cpu",
    ) -> "PBISCPipeline":
        root, selected_variant = _bundle_path(path_or_repo, revision, variant)
        manifest_sha256 = sha256_file(root / "manifest.json")
        manifest, index = verify_bundle(root)
        provenance = read_json(root / "provenance.json")
        if not Path(path_or_repo).expanduser().is_dir() and not provenance.get("publishable", False):
            raise ValueError("Hub model is a local candidate and has no pinned dataset revision")
        config = read_json(root / "config.json")
        validate_provenance(provenance, config)
        if selected_variant is not None and config.get("variant") != selected_variant:
            raise ValueError("requested variant does not match bundle configuration")
        conditioner_state = read_json(root / "conditioner.json")
        scaler_state = read_json(root / "value_scaler.json")
        with np.load(root / "gene_panel.npz", allow_pickle=False) as archive:
            panel = {key: archive[key].copy() for key in archive.files}
        validate_dataset_binding(root, provenance, panel["full_gene_ids"])
        denoiser_config, conditioner, scaler = validate_components(config, panel, conditioner_state, scaler_state)
        state: dict[str, torch.Tensor] = {}
        weight_map = index["weight_map"]
        for filename in sorted(set(weight_map.values())):
            expected = {name for name, shard in weight_map.items() if shard == filename}
            with safe_open(root / filename, framework="pt", device="cpu") as handle:
                if set(handle.keys()) != expected:
                    raise ValueError(f"tensor keys do not match safetensors index: {filename}")
                for name in handle.keys():
                    tensor = handle.get_tensor(name)
                    verify_tensor_finite(name, tensor)
                    state[name] = tensor
        validate_state_shapes(denoiser_config, state)
        with torch.device("meta"):
            denoiser = ConditionalSBDDenoiser(denoiser_config)
        denoiser.load_state_dict(state, strict=True, assign=True)
        resolved_device = torch.device(device)
        diffusion = SparseDataDiffusion(denoiser, SparseDiffusionConfig(**config["diffusion_config"])).to(resolved_device)
        diffusion.eval()
        result = cls()
        result.bundle_path = root
        if sha256_file(root / "manifest.json") != manifest_sha256:
            raise RuntimeError("model manifest changed during loading")
        result.manifest_sha256 = manifest_sha256
        result.manifest = manifest
        result.config = config
        result.provenance = provenance
        result.revision = revision
        result.diffusion = diffusion
        result.conditioner = conditioner
        result.scaler = scaler
        result.device = resolved_device
        result.full_gene_ids = panel["full_gene_ids"]
        result.panel_positions = panel["gene_positions"].astype(np.int64)
        result.gene_ids = panel["gene_ids"]
        result.gene_symbols = panel["gene_symbols"]
        result.gene_measurement_coverage = panel["gene_measurement_coverage"]
        result.corpus_fingerprint = result.provenance.get("corpus_fingerprint", "")
        return result

    def _streams(self) -> SimpleNamespace:
        return SimpleNamespace(
            data_module=SimpleNamespace(
                base=SimpleNamespace(gene_panel=pd.DataFrame({"gene_id": self.full_gene_ids})),
                panel_positions=self.panel_positions,
            ), conditioner=self.conditioner,
        )

    def sample(
        self, condition_npz: str | Path, *, cells_per_bulk: int = 256,
        batch_size: int = 32, steps: int | None = None, seed: int = 0,
        eta: float = 0.0, active_logit_threshold: float | None = None,
        proportion_csv: str | Path | None = None,
        override_cells_per_bulk: int | None = None,
    ) -> dict[str, Any]:
        """Sample with per-cell CPU RNG and deterministic DDIM (eta=0).

        ``cells_per_bulk`` is a fallback when the NPZ omits it. Use the explicit
        override to replace counts specified in a condition file. Generated
        count-scale values are continuous predictions, not measured raw counts.
        Numerical results may vary by device/build despite identical noise.
        """
        if isinstance(cells_per_bulk, bool) or not isinstance(cells_per_bulk, int) or cells_per_bulk <= 0:
            raise ValueError("cells_per_bulk must be a positive integer")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if float(eta) != 0.0:
            raise ValueError("the release sampler requires deterministic DDIM eta=0")
        sampling = self.config["sampling"]
        resolved_steps = sampling["steps"] if steps is None else steps
        if not isinstance(resolved_steps, int) or isinstance(resolved_steps, bool) or resolved_steps <= 0:
            raise ValueError("steps must be a positive integer")
        threshold = float(sampling["active_logit_threshold"] if active_logit_threshold is None else active_logit_threshold)
        if not np.isfinite(threshold):
            raise ValueError("active_logit_threshold must be finite")
        external = load_external_bulk_conditions(
            condition_npz, self._streams(), default_cells_per_bulk=cells_per_bulk,
            require_gene_ids=True,
        )
        if external.base_conditions.shape[0] == 0 or np.any(external.cells_per_bulk <= 0):
            raise ValueError("external conditions must request at least one cell per bulk")
        if override_cells_per_bulk is not None:
            if not isinstance(override_cells_per_bulk, int) or isinstance(override_cells_per_bulk, bool) or override_cells_per_bulk <= 0:
                raise ValueError("override_cells_per_bulk must be a positive integer")
            external = replace(external, cells_per_bulk=np.full(external.cells_per_bulk.shape, override_cells_per_bulk, dtype=np.int64))
        hint = self.config.get("proportion_hint")
        hint_info = None
        if hint is None and proportion_csv is not None:
            raise ValueError("this model has no proportion hint contract")
        if hint is not None:
            if proportion_csv is None:
                raise ValueError("this model requires proportion_csv for its trained hint contract")
            labels = hint["labels"]
            values = load_hint_csv(proportion_csv, labels, sample_ids=[str(s) for s in external.sample_ids])
            if values.shape != (external.base_conditions.shape[0], len(labels)):
                raise ValueError("proportion hint shape mismatch")
            external = replace(external, base_conditions=np.concatenate((external.base_conditions, values), axis=1).astype(np.float32))
            hint_info = {"csv_sha256": sha256_file(Path(proportion_csv)), "labels": labels}
        output = generate_external_bulks_cpu_noise(
            self.diffusion, external, device=self.device, scaler=self.scaler,
            batch_size=batch_size, steps=resolved_steps, eta=0.0,
            active_logit_threshold=threshold, seed=seed,
        )
        output.update({
            "gene_positions": self.panel_positions, "gene_ids": self.gene_ids,
            "gene_symbols": self.gene_symbols,
            "gene_measurement_coverage": self.gene_measurement_coverage,
            "bundle_schema": BUNDLE_SCHEMA, "variant": self.config["variant"],
            "bundle_manifest_sha256": self.manifest_sha256,
            "model_revision": self.revision,
            "source_checkpoint_sha256": self.provenance["source_checkpoint_sha256"],
            "code_revision": self.provenance["code_revision"],
            "data_revision": self.provenance["data_revision"],
            "data_repo": self.provenance["data_repo"],
            "data_release_manifest_sha256": self.provenance["data_release_manifest_sha256"],
            "dataset_complete_at_export": self.provenance["dataset_complete_at_export"],
            "dataset_manifest_corpus_fingerprint_validated": True,
            "weights": self.config["weights"], "noise_device": "cpu",
            "corpus_fingerprint": self.corpus_fingerprint,
            "corpus_fingerprint_validated": False,
            "torch_version": str(torch.__version__), "numpy_version": str(np.__version__),
            "device": str(self.device), "proportion_hint": hint_info,
            "output_units": self.config["output_units"],
        })
        output["validation"] = verify_output_contract(output, self)
        return output

    @staticmethod
    def save_sample(output: str | Path, sample: Mapping[str, Any]) -> None:
        """Write NPZ arrays plus JSON metadata without pickled Python objects."""
        path = Path(output).expanduser()
        if path.suffix != ".npz":
            raise ValueError("sample output must have .npz extension")
        if path.exists():
            raise FileExistsError(f"refusing to overwrite sample: {path}")
        save_preview(path, sample)


def sample_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample a checksummed PBISC diffusion release bundle")
    parser.add_argument("--model", required=True, help="local bundle directory or Hub repo ID")
    parser.add_argument("--revision", help="immutable Hub model commit")
    parser.add_argument("--variant")
    parser.add_argument("--conditions", required=True, help="canonical full-axis bulk NPZ")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cells-per-bulk", type=int, default=256)
    parser.add_argument("--override-cells-per-bulk", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--proportion-csv")
    parser.add_argument("--active-logit-threshold", type=float)
    args = parser.parse_args(argv)
    pipe = PBISCPipeline.from_pretrained(args.model, revision=args.revision, variant=args.variant, device=args.device)
    result = pipe.sample(
        args.conditions, cells_per_bulk=args.cells_per_bulk, batch_size=args.batch_size,
        steps=args.steps, seed=args.seed, proportion_csv=args.proportion_csv,
        active_logit_threshold=args.active_logit_threshold,
        override_cells_per_bulk=args.override_cells_per_bulk,
    )
    pipe.save_sample(args.output, result)
    print(args.output)
    return 0
