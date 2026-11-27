"""Build a local clinical 6K inference bundle using the repository's safe exporter."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
VARIANT = "local-6k-1x-e16-ema"


def validate_training_run(provenance, run):
    actual = provenance["checkpoint_experiment_config"]
    if (provenance["source_checkpoint_schema"] != "pbisc_sdd.checkpoint.ladder.v1"
            or provenance["epochs_completed"] != 16 or provenance["global_step"] != 764249
            or actual["experiment_id"] != run["experiment_id"]):
        raise ValueError("Expected the completed 16-slot all-cell clinical pretraining run")
    # Paths are relocated by the trainer. Compare the original learning, sampling and data contracts.
    for section in ("model", "diffusion", "training", "sampling", "data"):
        for key, value in run[section].items():
            if section == "data" and key in {"coverage_audit_summary", "gene_positions_path",
                                             "gene_selection_manifest", "topup_manifest"}:
                continue
            if actual[section].get(key) != value:
                raise ValueError(f"Checkpoint training recipe differs at {section}.{key}")


def export_ema(checkpoint, data_root, output, run, profile_sha, dataset):
    # The installed inference-only wheel intentionally omits trusted-pickle conversion.
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    from pbisc.inference.bundle import read_json, sha256_file, verify_bundle, write_json
    from pbisc.inference.export import export_checkpoint

    manifest = data_root / "release.json"
    if sha256_file(manifest) != dataset["release"]["sha256"]:
        raise ValueError("Training release.json differs from the pinned HF corpus")
    positions = data_root / "panels/6k/gene_positions.npy"
    if sha256_file(positions) != run["data"]["gene_positions_sha256"]:
        raise ValueError("The restored 6K panel differs from the pretraining profile")
    output = output.expanduser().absolute()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--verify", "HEAD"], text=True).strip()
    with TemporaryDirectory(prefix=".pbisc-ema-export-", dir=output.parent) as scratch:
        bundle = Path(scratch) / VARIANT
        export_checkpoint(checkpoint, bundle, weights="ema", variant=VARIANT, trusted_local_checkpoint=True,
                          gene_panel=data_root / "source/metadata/var.parquet", data_repo=dataset["repo_id"],
                          data_manifest=manifest, local_candidate=True, code_revision=commit)
        prov_path = bundle / "provenance.json"
        prov = read_json(prov_path)
        validate_training_run(prov, run)
        with np.load(bundle / "gene_panel.npz", allow_pickle=False) as axis:
            if not np.array_equal(axis["gene_positions"], np.load(positions, allow_pickle=False)):
                raise ValueError("Checkpoint output coordinates differ from the clinical 6K axis")
        config = read_json(bundle / "config.json")["model_config"]
        if config["n_genes"] != 6000 or config["condition_dim"] != 18006:
            raise ValueError("Expected clinical 6K denoiser input and output dimensions")
        if any(config.get(k) != v for k, v in run["model"].items()):
            raise ValueError("Checkpoint denoiser differs from the clinical architecture")
        prov.pop("checkpoint_experiment_config")
        prov.update(training_profile_sha256=profile_sha, training_epoch=16,
                    training_dataset_revision=dataset["revision"])
        write_json(prov_path, prov)
        checks = read_json(bundle / "manifest.json")
        checks["files"]["provenance.json"] = {"size": prov_path.stat().st_size, "sha256": sha256_file(prov_path)}
        write_json(bundle / "manifest.json", checks)
        verify_bundle(bundle)
        if output.exists():
            raise FileExistsError(output)
        bundle.rename(output)
    print(output)
