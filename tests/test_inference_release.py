"""CPU-only release contracts using a tiny denoiser and the full input axis."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from pbisc.inference import PBISCPipeline, export_checkpoint
from pbisc.inference._sampling import EmbeddedAnnotationFreeConditioner
from pbisc.inference.bundle import N_CANONICAL_GENES, sha256_file, verify_bundle
from pbisc_sdd.data import SparseValueScaler
from pbisc_sdd.diffusion import SparseDiffusionConfig
from pbisc_sdd.experiment import generate_external_bulks, load_external_bulk_conditions
from pbisc_sdd.model import ConditionalSBDDenoiser, SparseDenoiserConfig


@pytest.fixture
def release_inputs(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    n_full = N_CANONICAL_GENES
    positions = np.array([1, 5, 16, 19], dtype=np.int64)
    full_ids = np.asarray([f"ENSG{i:011d}" for i in range(n_full)])
    config = SparseDenoiserConfig(n_genes=4, condition_dim=18, hidden_dims=(16, 8),
                                 time_embedding_dim=8, context_dim=8)
    model = ConditionalSBDDenoiser(config)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    ema = {k: v.clone() + 0.01 for k, v in state.items()}
    full_coverage = np.linspace(0.1, 1, n_full, dtype=np.float32)
    conditioner = {
        "schema_version": "pbisc_sdd.subset_conditioner.v1", "panel_positions": positions,
        "full_conditioner_state": {
            "schema_version": "model7.annotation_free_conditioner.v1",
            "condition_mode": "bio_bulk_depth", "n_genes": n_full, "dim": n_full + 6,
            "eps": 1e-6, "clip_z": 8.0,
            "feature_names": [f"bulk_gene::{i}" for i in range(n_full)] + list(EmbeddedAnnotationFreeConditioner.SCALAR_FEATURE_NAMES),
            "gene_mean": np.zeros(n_full, dtype=np.float32),
            "gene_std": np.ones(n_full, dtype=np.float32),
            "scalar_mean": np.zeros(6, dtype=np.float32),
            "scalar_std": np.ones(6, dtype=np.float32),
        },
    }
    payload = {
        "schema_version": "pbisc_sdd.checkpoint.ladder.v1", "model_config": asdict(config),
        "diffusion_config": asdict(SparseDiffusionConfig()),
        "value_scaler": SparseValueScaler().state_dict(),
        "model_state": state, "ema_state": {"model_state": ema},
        "conditioner_state": conditioner, "gene_positions": positions,
        "gene_ids": full_ids[positions], "gene_symbols": np.array(["A", "B", "C", "D"]),
        "gene_measurement_coverage": full_coverage[positions],
        "full_gene_measurement_coverage": full_coverage, "corpus_fingerprint": "a" * 64,
        "experiment_config": {"sampling": {"steps": 3, "eta": 0.0}, "training": {"seed": 7}},
        "epoch": 3,
    }
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(payload, checkpoint)
    gene_panel = tmp_path / "full_genes.npz"
    np.savez(gene_panel, gene_ids=full_ids)
    dataset_release = tmp_path / "dataset-release.json"
    dataset_release.write_text(json.dumps({
        "schema_version": "pbisc.dataset_release.v1", "complete": True,
        "corpus_fingerprint": payload["corpus_fingerprint"],
        "assets": [{"path": "source/metadata/var.parquet", "sha256": sha256_file(gene_panel),
                    "size_bytes": gene_panel.stat().st_size}],
    }))

    def hf_hub_download(**kwargs):
        assert kwargs == {"repo_id": "test/data", "filename": "release.json",
                          "repo_type": "dataset", "revision": "b" * 40}
        return str(dataset_release)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", hf_hub_download)
    conditions = tmp_path / "conditions.npz"
    raw = np.zeros((2, n_full), dtype=np.float32)
    raw[:, positions] = np.array([[0, 1, 3, 5], [1, 1, 4, 6]])
    measured = np.ones_like(raw)
    measured[:, 0] = 0
    available = np.ones_like(raw, dtype=np.uint8)
    available[:, positions[2]] = 0
    np.savez(conditions, gene_ids=full_ids, bulk_counts=raw,
             bulk_measurement_fraction=measured, output_availability_mask=available,
             recipe_k=np.array([5, 6]), cells_per_bulk=np.array([3, 4]),
             sample_ids=np.array(["a", "b"]))
    return checkpoint, gene_panel, conditions, payload


def _export(tmp_path, release_inputs, **kwargs):
    checkpoint, panel, _, _ = release_inputs
    return export_checkpoint(checkpoint, tmp_path / "bundle", gene_panel=panel,
                             trusted_local_checkpoint=True, variant="test", code_revision="a" * 40,
                             data_revision="b" * 40, data_repo="test/data", **kwargs)


def _rehash(root: Path, name: str):
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"][name] = {"size": (root / name).stat().st_size, "sha256": sha256_file(root / name)}
    path.write_text(json.dumps(manifest))


def test_ema_export_roundtrip_matches_canonical_cpu_sampling(tmp_path, release_inputs):
    bundle = _export(tmp_path, release_inputs, max_shard_bytes=1024)
    pipe = PBISCPipeline.from_pretrained(bundle, variant="test")
    checkpoint, _, conditions, payload = release_inputs
    for key, expected in payload["ema_state"]["model_state"].items():
        assert torch.equal(pipe.diffusion.denoiser.state_dict()[key], expected)
    assert pipe.provenance["source_checkpoint_sha256"] == sha256_file(checkpoint)
    assert pipe.provenance["checkpoint_experiment_config"] == payload["experiment_config"]
    generated = pipe.sample(conditions, batch_size=2, seed=11)
    external = load_external_bulk_conditions(conditions, pipe._streams(), default_cells_per_bulk=2)
    reference = generate_external_bulks(pipe.diffusion, external, device=torch.device("cpu"),
                                       scaler=pipe.scaler, batch_size=2, steps=3, eta=0.0,
                                       active_logit_threshold=0.0, seed=11)
    for key in ("generated_log1p", "generated_counts", "active_mask", "support_mask", "active_logits", "bulk_index"):
        assert np.array_equal(generated[key], reference[key]), key
    other_batch = pipe.sample(conditions, batch_size=3, seed=11)
    np.testing.assert_allclose(generated["generated_log1p"], other_batch["generated_log1p"], atol=1e-6, rtol=1e-6)
    assert generated["validation"]["unavailable_nonzero"] == 0
    assert generated["generated_log1p"].shape == (7, 4)
    pipe.save_sample(tmp_path / "sample.npz", generated)
    with np.load(tmp_path / "sample.npz", allow_pickle=False) as archive:
        assert json.loads(str(archive["metadata_json"]))["noise_device"] == "cpu"


def test_raw_export_and_cell_count_override(tmp_path, release_inputs):
    pipe = PBISCPipeline.from_pretrained(_export(tmp_path, release_inputs, weights="raw"))
    for key, expected in release_inputs[3]["model_state"].items():
        assert torch.equal(pipe.diffusion.denoiser.state_dict()[key], expected)
    output = pipe.sample(release_inputs[2], override_cells_per_bulk=1)
    assert output["generated_log1p"].shape == (2, 4)


def test_unselected_gene_drift_is_rejected(tmp_path, release_inputs):
    pipe = PBISCPipeline.from_pretrained(_export(tmp_path, release_inputs))
    path = release_inputs[2]
    with np.load(path, allow_pickle=False) as archive:
        contents = {k: archive[k] for k in archive.files}
    contents["gene_ids"][[0, 2]] = contents["gene_ids"][[2, 0]]
    np.savez(path, **contents)
    with pytest.raises(ValueError, match="canonical PBISC order"):
        pipe.sample(path)


@pytest.mark.parametrize("filename", ["config.json", "conditioner.json", "value_scaler.json", "gene_panel.npz", "provenance.json", "dataset_release.json", "model.safetensors.index.json", "model-00001-of-00001.safetensors"])
def test_every_asset_checksum_is_verified_before_model_loading(tmp_path, release_inputs, filename):
    root = _export(tmp_path, release_inputs)
    path = root / filename
    value = bytearray(path.read_bytes())
    value[len(value) // 2] ^= 1
    path.write_bytes(value)
    with pytest.raises(ValueError, match="checksum mismatch"):
        PBISCPipeline.from_pretrained(root)


def test_missing_manifest_entry_and_unlisted_weights_are_rejected(tmp_path, release_inputs):
    root = _export(tmp_path, release_inputs)
    (root / "foreign.pt").write_bytes(b"never load me")
    with pytest.raises(ValueError, match="unlisted"):
        verify_bundle(root)
    (root / "foreign.pt").unlink()
    manifest = json.loads((root / "manifest.json").read_text())
    del manifest["files"]["model-00001-of-00001.safetensors"]
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="missing from checksum"):
        verify_bundle(root)


def test_inconsistent_gene_panel_rejected_even_with_recomputed_checksum(tmp_path, release_inputs):
    root = _export(tmp_path, release_inputs)
    path = root / "gene_panel.npz"
    with np.load(path, allow_pickle=False) as archive:
        contents = {k: archive[k] for k in archive.files}
    contents["full_gene_ids"][[1, 2]] = contents["full_gene_ids"][[2, 1]]
    np.savez(path, **contents)
    _rehash(root, path.name)
    with pytest.raises(ValueError, match="full input gene axis"):
        PBISCPipeline.from_pretrained(root)


def test_unsupported_checkpoint_schema_and_incomplete_axis_rejected(tmp_path, release_inputs):
    checkpoint, panel, _, payload = release_inputs
    payload["schema_version"] = "unknown"
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="unsupported"):
        _export(tmp_path, release_inputs)
    np.savez(panel, gene_ids=payload["gene_ids"])
    with pytest.raises(ValueError, match="20,097"):
        _export(tmp_path, release_inputs)


def test_trusted_local_conversion_and_pinned_remote_revision_required(tmp_path, release_inputs, monkeypatch):
    def no_pickle(*args, **kwargs):
        raise AssertionError("must not load a checkpoint")
    monkeypatch.setattr(torch, "load", no_pickle)
    with pytest.raises(ValueError, match="trusted_local_checkpoint"):
        export_checkpoint(release_inputs[0], tmp_path / "bundle", gene_panel=release_inputs[1],
                          variant="test", code_revision="a" * 40, data_revision="b" * 40, data_repo="test/data")
    with pytest.raises(ValueError, match="immutable"):
        PBISCPipeline.from_pretrained("example/model", revision="main")
    with pytest.raises(FileNotFoundError):
        PBISCPipeline.from_pretrained(release_inputs[0])


def test_invalid_eta_missing_gene_ids_and_mask_violation_rejected(tmp_path, release_inputs):
    pipe = PBISCPipeline.from_pretrained(_export(tmp_path, release_inputs))
    path = release_inputs[2]
    with pytest.raises(ValueError, match="eta=0"):
        pipe.sample(path, eta=0.1)
    with np.load(path, allow_pickle=False) as archive:
        contents = {k: archive[k] for k in archive.files}
    saved_ids = contents.pop("gene_ids")
    np.savez(path, **contents)
    with pytest.raises(ValueError, match="requires gene_ids"):
        pipe.sample(path)
    contents["gene_ids"] = saved_ids
    contents["bulk_counts"][:, 0] = 1
    np.savez(path, **contents)
    with pytest.raises(ValueError, match="unmeasured"):
        pipe.sample(path)


def test_shape_and_nonfinite_weights_fail_before_publication(tmp_path, release_inputs):
    checkpoint, _, _, payload = release_inputs
    name = next(iter(payload["ema_state"]["model_state"]))
    payload["ema_state"]["model_state"][name].reshape(-1)[0] = float("nan")
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="non-finite"):
        _export(tmp_path, release_inputs)
    assert not (tmp_path / "bundle").exists()
    assert not list(tmp_path.glob(".bundle.tmp-*"))


def test_local_candidate_has_real_manifest_digest_and_no_fake_revision(tmp_path, release_inputs):
    manifest = tmp_path / "dataset-release.json"
    contents = json.loads(manifest.read_text())
    contents["complete"] = False
    manifest.write_text(json.dumps(contents))
    checkpoint, panel, conditions, _ = release_inputs
    root = export_checkpoint(checkpoint, tmp_path / "bundle", gene_panel=panel,
                             trusted_local_checkpoint=True, variant="test", code_revision="a" * 40,
                             data_repo="test/data", local_candidate=True, data_manifest=manifest)
    pipe = PBISCPipeline.from_pretrained(root)
    assert pipe.provenance["data_revision"] is None
    assert pipe.provenance["publishable"] is False
    assert pipe.provenance["local_data_manifest_sha256"] == sha256_file(manifest)
    assert pipe.provenance["data_release_manifest_sha256"] == sha256_file(manifest)
    assert pipe.provenance["dataset_complete_at_export"] is False
    assert pipe.provenance["dataset_manifest_corpus_fingerprint_validated"] is True
    result = pipe.sample(conditions, override_cells_per_bulk=1)
    assert result["data_revision"] is None


def test_exported_tensor_shape_mismatch_rejected(tmp_path, release_inputs):
    checkpoint, _, _, payload = release_inputs
    name = next(iter(payload["ema_state"]["model_state"]))
    payload["ema_state"]["model_state"][name] = torch.zeros(1)
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="tensor shape"):
        _export(tmp_path, release_inputs)


def _model_repository(tmp_path: Path, release_inputs) -> Path:
    bundle = _export(tmp_path, release_inputs)
    repository = tmp_path / "model-repository"
    destination = repository / "variants" / "test"
    destination.parent.mkdir(parents=True)
    bundle.rename(destination)
    release = {
        "schema_version": "pbisc.model_release.v1", "default_variant": "test",
        "variants": {"test": {"path": "variants/test", "manifest_sha256": sha256_file(destination / "manifest.json")}},
    }
    (repository / "release.json").write_text(json.dumps(release))
    return repository


def test_local_model_root_uses_release_default_and_variants_layout(tmp_path, release_inputs):
    repository = _model_repository(tmp_path, release_inputs)
    default = PBISCPipeline.from_pretrained(repository)
    explicit = PBISCPipeline.from_pretrained(repository, variant="test")
    direct = PBISCPipeline.from_pretrained(repository / "variants" / "test")
    assert default.bundle_path == repository / "variants" / "test"
    assert default.bundle_path == explicit.bundle_path == direct.bundle_path


@pytest.mark.parametrize("variant", [None, "test"])
def test_mocked_hub_load_is_pinned_and_downloads_only_selected_variant(tmp_path, release_inputs, monkeypatch, variant):
    repository = _model_repository(tmp_path, release_inputs)
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(repository)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    pipe = PBISCPipeline.from_pretrained("test/remote-release", revision="c" * 40, variant=variant)
    assert pipe.bundle_path == repository / "variants" / "test"
    assert len(calls) == 2
    assert all(call["revision"] == "c" * 40 and call["repo_type"] == "model" for call in calls)
    assert calls[0]["allow_patterns"] == ["release.json"]
    assert calls[1]["allow_patterns"] == ["variants/test/*.json", "variants/test/*.npz", "variants/test/*.safetensors"]


def test_release_index_checksum_path_and_default_fail_closed(tmp_path, release_inputs):
    repository = _model_repository(tmp_path, release_inputs)
    release_path = repository / "release.json"
    release = json.loads(release_path.read_text())
    release["variants"]["test"]["manifest_sha256"] = "0" * 64
    release_path.write_text(json.dumps(release))
    with pytest.raises(ValueError, match="manifest checksum"):
        PBISCPipeline.from_pretrained(repository)
    release["variants"]["test"]["path"] = "../outside"
    release_path.write_text(json.dumps(release))
    with pytest.raises(ValueError, match="variant path"):
        PBISCPipeline.from_pretrained(repository)
    release["default_variant"] = "../outside"
    release_path.write_text(json.dumps(release))
    with pytest.raises(ValueError, match="single safe"):
        PBISCPipeline.from_pretrained(repository)
    release.pop("default_variant")
    release_path.write_text(json.dumps(release))
    with pytest.raises(ValueError, match="no default_variant"):
        PBISCPipeline.from_pretrained(repository)
    release_path.unlink()
    with pytest.raises(ValueError, match="legacy models"):
        PBISCPipeline.from_pretrained(repository)
    # Explicit variants remain addressable when a legacy root has no index.
    assert PBISCPipeline.from_pretrained(repository, variant="test").config["variant"] == "test"


def test_export_rejects_fabricated_unselected_axis_even_when_selected_ids_match(tmp_path, release_inputs):
    panel = release_inputs[1]
    with np.load(panel, allow_pickle=False) as archive:
        ids = archive["gene_ids"].copy()
    ids[0] = "ENSG99999999999"  # Position 0 is absent from the model output panel.
    np.savez(panel, gene_ids=ids)
    with pytest.raises(ValueError, match="canonical gene asset SHA256"):
        _export(tmp_path, release_inputs)


def test_export_rejects_checkpoint_from_another_corpus(tmp_path, release_inputs):
    checkpoint, _, _, payload = release_inputs
    payload["corpus_fingerprint"] = "f" * 64
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="corpus_fingerprint differs"):
        _export(tmp_path, release_inputs)


def test_revision_bound_export_requires_complete_pinned_release_and_matching_local_copy(tmp_path, release_inputs):
    manifest = tmp_path / "dataset-release.json"
    release = json.loads(manifest.read_text())
    release["complete"] = False
    manifest.write_text(json.dumps(release))
    with pytest.raises(ValueError, match="complete pinned dataset"):
        _export(tmp_path, release_inputs)
    release["complete"] = True
    manifest.write_text(json.dumps(release))
    wrong_copy = tmp_path / "other-release.json"
    wrong_copy.write_text(json.dumps({**release, "note": "not the pinned manifest"}))
    with pytest.raises(ValueError, match="differs from pinned Hub"):
        _export(tmp_path, release_inputs, data_manifest=wrong_copy)
    bundle = _export(tmp_path, release_inputs, data_manifest=manifest)
    assert (bundle / "dataset_release.json").read_bytes() == manifest.read_bytes()


def test_offline_loader_checks_dataset_binding_consistency(tmp_path, release_inputs):
    root = _export(tmp_path, release_inputs)
    path = root / "provenance.json"
    provenance = json.loads(path.read_text())
    provenance["corpus_fingerprint"] = "f" * 64
    path.write_text(json.dumps(provenance))
    _rehash(root, path.name)
    with pytest.raises(ValueError, match="corpus_fingerprint differs"):
        PBISCPipeline.from_pretrained(root)


def test_sample_provenance_retains_manifest_that_was_loaded(tmp_path, release_inputs):
    root = _export(tmp_path, release_inputs)
    pipe = PBISCPipeline.from_pretrained(root)
    original_digest = sha256_file(root / "manifest.json")
    (root / "manifest.json").write_text("{}\n")
    output = pipe.sample(release_inputs[2], override_cells_per_bulk=1)
    assert output["bundle_manifest_sha256"] == original_digest


@pytest.mark.parametrize("cohort", [None, "example_cohort"])
def test_paper_cli_streaming_uses_original_per_cell_seeds(tmp_path, release_inputs, monkeypatch, cohort):
    """Changing I/O boundaries must retain the study's initial-noise and support draws."""
    import runpy
    import sys

    project = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(project))
    monkeypatch.syspath_prepend(str(project / "inference"))
    from dataclasses import replace
    from pbisc.inference._sampling import generate_external_bulks_cpu_noise

    bundle = _export(tmp_path, release_inputs)
    pipe = PBISCPipeline.from_pretrained(bundle)
    conditions = release_inputs[2]
    external = load_external_bulk_conditions(conditions, pipe._streams(), default_cells_per_bulk=4000)
    if cohort:
        # Independent frozen offsets for the clinical SHA-256 policy, seed 78, samples a and b.
        offsets = (270389460068833187, 1026802455850204335)
        rows = []
        for i, offset in enumerate(offsets):
            one = replace(external, **{key: getattr(external, key)[i:i+1] for key in
                ('base_conditions','bulk_measurement_fraction','output_availability_mask','sample_ids','recipe_k','cells_per_bulk')})
            generated = generate_external_bulks_cpu_noise(pipe.diffusion, one, device=pipe.device, scaler=pipe.scaler,
                seed=78+offset, steps=50, eta=0.0, batch_size=2, active_logit_threshold=0.0,
                support_readout='bernoulli', artifact_profile='benchmark')
            rows.append(generated['generated_counts'])
        expected = {'generated_counts': np.concatenate(rows), 'bulk_index': np.repeat(np.arange(len(rows)), external.cells_per_bulk)}
    else:
        expected = generate_external_bulks_cpu_noise(pipe.diffusion, external, device=pipe.device, scaler=pipe.scaler,
            seed=78, steps=50, eta=0.0, batch_size=2, active_logit_threshold=0.0,
            support_readout='bernoulli', artifact_profile='benchmark')
    dest = tmp_path / "paper_counts.npz"
    script = project / "inference/sample.py"
    argv = [str(script), "--model", str(bundle), "--conditions", str(conditions),
            "--output", str(dest), "--seed", "78", "--batch-size", "2"]
    if cohort:
        argv.extend(["--cohort", cohort])
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(script), run_name="__main__")
    with np.load(dest, allow_pickle=False) as actual:
        assert actual["counts"].dtype == np.int32
        np.testing.assert_array_equal(actual["counts"], np.ceil(expected["generated_counts"]))
        np.testing.assert_array_equal(actual["bulk_index"], expected["bulk_index"])
        assert actual["bundle_manifest_sha256"].item() == pipe.manifest_sha256
