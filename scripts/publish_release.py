#!/usr/bin/env python3
"""Publish an immutable PBISC dataset, then a revision-bound model release.

Remote writes require an existing Hugging Face login. No token is accepted on
this command line or written to publisher receipts. Run --dry-run first.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
from glob import escape as glob_escape
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
from typing import Any, Callable, Sequence

from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

LEGACY_REVISION = "b1b84d60ea084bcd12fb14747d3dc485fb61ec53"
LEGACY_TAG = "legacy-pre-diffusion-20260916"
MODEL_REPO = "junidude14/PBISC"
DATA_REPO = "junidude14/PBISC-data"
VARIANT = "paper-2k-e3-ema"
TRAINING_FILES = ("resume.pt", "effective_config.json", "provenance.json", "ALLCELL_DATA_CONTRACT.json")
BUFFER = 1024 * 1024


class AuthenticationRequired(RuntimeError):
    """Authentication failed before any publication mutation."""


def read_json(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text())
    if not isinstance(result, dict):
        raise ValueError(f"JSON object required: {path}")
    return result


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def file_hash(path: Path, *, git: bool = False) -> str:
    digest = hashlib.sha1() if git else hashlib.sha256()
    if git:
        digest.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BUFFER), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_path(root: Path, relative: str) -> Path:
    parsed = PurePosixPath(relative)
    if (not relative or parsed.is_absolute() or "\\" in relative
            or any(part in {"", ".", ".."} or part.startswith(".") for part in relative.split("/"))):
        raise ValueError(f"unsafe or hidden publication path: {relative!r}")
    path = root.joinpath(*parsed.parts)
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"publication path escapes its source root: {relative}")
    return path


def asset(path: Path, relative: str) -> dict[str, Any]:
    return {"path": relative, "size_bytes": path.stat().st_size, "sha256": file_hash(path)}


def sanitize_error(error: BaseException) -> str:
    text = re.sub(r"hf_[A-Za-z0-9]+", "[REDACTED]", str(error))
    text = re.sub(r"(?i)(authorization[=: ]+|bearer\s+)\S+", r"\1[REDACTED]", text)
    return text[:2000]


def check_auth(api: HfApi) -> str:
    try:
        identity = api.whoami()
    except Exception:
        raise AuthenticationRequired("Hugging Face login is unavailable. With the publisher's Python environment, run: python -c 'from huggingface_hub import login; login()'. Then retry --check-auth. No remote changes were made.") from None
    name = str(identity.get("name", ""))
    if name != "junidude14":
        raise AuthenticationRequired("Log in to the intended Hugging Face account junidude14 before publishing. No remote changes were made.")
    return name


def validate_code_revision(revision: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("--code-revision must be a full immutable Git commit SHA")
    repository = Path(__file__).resolve().parents[1]
    result = subprocess.run(["git", "cat-file", "-t", revision], cwd=repository,
                            capture_output=True, text=True, check=False)
    if result.returncode or result.stdout.strip() != "commit":
        raise ValueError("--code-revision is not an existing commit in this PBISC checkout")
    present = subprocess.run(["git", "cat-file", "-e", f"{revision}:src/pbisc/inference/export.py"],
                             cwd=repository, capture_output=True, check=False)
    clean = subprocess.run(["git", "diff", "--quiet", revision, "--", "src", "scripts/publish_release.py", "pyproject.toml"],
                           cwd=repository, capture_output=True, check=False)
    if present.returncode or clean.returncode:
        raise ValueError("--code-revision must contain the current committed PBISC implementation and publisher")


def validate_dataset(root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    release = read_json(root / "release.json")
    if release.get("schema_version") != "pbisc.dataset_release.v1" or release.get("complete") is not True:
        raise ValueError("dataset release must be complete before publication")
    shards = release.get("shards", [])
    expected_shards = {row["shard_id"] for row in shards}
    assets = release.get("assets", [])
    archives = {row.get("shard_id") for row in assets if row.get("kind") == "tar"}
    if (not shards or len(expected_shards) != len(shards) or archives != expected_shards
            or int(release.get("completed_shards", -1)) != len(shards)
            or int(release.get("summary", {}).get("n_shards", -1)) != len(shards)):
        raise ValueError("dataset completed shard coverage is inconsistent")
    paths: set[str] = set()
    for entry in assets:
        relative = entry["path"]
        if relative == "release.json" or relative in paths:
            raise ValueError("dataset asset paths must be unique and exclude release.json")
        paths.add(relative)
        path = checked_path(root, relative)
        if not path.is_file() or path.stat().st_size != int(entry["size_bytes"]):
            raise ValueError(f"missing or wrong-size dataset asset: {relative}")
        if not re.fullmatch(r"[0-9a-f]{64}", str(entry.get("sha256", ""))):
            raise ValueError(f"missing asset SHA256: {relative}")
    for entry in assets:
        if entry.get("kind") == "tar" and entry.get("members_path") not in paths:
            raise ValueError("archive member checksums are missing")
    return release, assets


@dataclass
class Options:
    dataset_dir: Path
    model_source: Path
    bound_model_dir: Path
    state_dir: Path
    code_revision: str
    batch_size: int = 50
    dataset_card: Path | None = None
    model_card: Path | None = None
    data_tag: str = "data-v1"
    model_tag: str = "diffusion-v1"


class Publisher:
    def __init__(self, api: HfApi, options: Options, *, exporter: Callable[..., Path] | None = None,
                 bundle_verifier: Callable[..., Any] | None = None):
        self.api, self.options = api, options
        self.exporter, self.bundle_verifier = exporter, bundle_verifier
        self.state: dict[str, Any] = {}
        self.git_hashes: dict[str, str] = {}

    def event(self, event: str, **details: Any) -> None:
        record = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": event, **details}
        with (self.options.state_dir / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def save_state(self) -> None:
        write_json(self.options.state_dir / "status.json", self.state)

    def _optional_info(self, repo_id: str, repo_type: str, revision: str | None = None) -> Any | None:
        try:
            return self.api.repo_info(repo_id, repo_type=repo_type, revision=revision)
        except RevisionNotFoundError:
            if revision is not None:
                return None
            raise
        except RepositoryNotFoundError as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            if revision is None and status == 404:
                return None
            raise

    def _tag(self, repo_id: str, repo_type: str, tag: str, revision: str) -> None:
        existing = self._optional_info(repo_id, repo_type, tag)
        if existing is not None:
            if existing.sha != revision:
                raise ValueError(f"refusing to move existing immutable tag {repo_type}:{tag}")
            return
        self.api.create_tag(repo_id, repo_type=repo_type, tag=tag, revision=revision, exist_ok=False)
        if self.api.repo_info(repo_id, repo_type=repo_type, revision=tag).sha != revision:
            raise RuntimeError(f"new tag does not resolve to expected commit: {tag}")
        self.event("tag_verified", repo_type=repo_type, tag=tag, revision=revision)

    def _matches(self, root: Path, expected: dict[str, Any], remote: Any | None) -> bool:
        if remote is None or getattr(remote, "size", None) != expected["size_bytes"]:
            return False
        lfs = getattr(remote, "lfs", None)
        if lfs is not None:
            remote_sha = lfs.get("sha256", lfs.get("oid")) if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
            return remote_sha == expected["sha256"]
        key = f"{root}/{expected['path']}:{expected['sha256']}"
        if key not in self.git_hashes:
            path = checked_path(root, expected["path"])
            if file_hash(path) != expected["sha256"]:
                raise ValueError(f"local SHA256 changed: {expected['path']}")
            self.git_hashes[key] = file_hash(path, git=True)
        return getattr(remote, "blob_id", None) == self.git_hashes[key]

    def _remote(self, repo_id: str, repo_type: str, entries: Sequence[dict[str, Any]], revision: str) -> dict[str, Any]:
        if not entries:
            return {}
        rows = self.api.get_paths_info(repo_id, [entry["path"] for entry in entries],
                                       repo_type=repo_type, revision=revision)
        return {row.path: row for row in rows}

    def _verify_remote(self, repo_id: str, repo_type: str, root: Path,
                       entries: Sequence[dict[str, Any]], revision: str) -> None:
        for offset in range(0, len(entries), self.options.batch_size):
            batch = entries[offset:offset + self.options.batch_size]
            remote = self._remote(repo_id, repo_type, batch, revision)
            for entry in batch:
                if not self._matches(root, entry, remote.get(entry["path"])):
                    raise ValueError(f"remote content mismatch at {revision}: {entry['path']}")

    def _upload_assets(self, repo_id: str, repo_type: str, root: Path,
                       entries: Sequence[dict[str, Any]]) -> str:
        head = self.api.repo_info(repo_id, repo_type=repo_type).sha
        for offset in range(0, len(entries), self.options.batch_size):
            info = self.api.repo_info(repo_id, repo_type=repo_type)
            if repo_type == "dataset" and info.private is not True:
                raise RuntimeError("dataset privacy changed; refusing further uploads")
            if repo_type == "model" and {"private": info.private, "gated": info.gated} != self.state["model_visibility"]:
                raise RuntimeError("model visibility/gate changed; refusing further uploads")
            batch = entries[offset:offset + self.options.batch_size]
            remote = self._remote(repo_id, repo_type, batch, head)
            pending = []
            for entry in batch:
                if self._matches(root, entry, remote.get(entry["path"])):
                    continue
                if entry["path"] in remote:
                    raise ValueError(f"refusing to overwrite conflicting immutable asset: {entry['path']}")
                path = checked_path(root, entry["path"])
                if file_hash(path) != entry["sha256"]:
                    raise ValueError(f"local SHA256 changed: {entry['path']}")
                pending.append(entry)
            if pending:
                # Escape glob metacharacters: allow_patterns must match these exact files.
                result = self.api.upload_folder(repo_id=repo_id, repo_type=repo_type,
                    folder_path=root, allow_patterns=[glob_escape(e["path"]) for e in pending],
                    ignore_patterns=[".export/**", ".cache/**", ".git/**"],
                    parent_commit=head, commit_message=f"Add verified PBISC {repo_type} assets ({offset + 1}-{offset + len(batch)})")
                head = str(result.oid)
            self._verify_remote(repo_id, repo_type, root, batch, head)
            self.event("batch_verified", repo_type=repo_type, revision=head,
                       through=offset + len(batch), total=len(entries), uploaded=len(pending))
            self.state[f"{repo_type}_assets_through"] = offset + len(batch)
            self.save_state()
        return head

    def _publish_pointer(self, repo_id: str, repo_type: str, root: Path, relative: str,
                         head: str) -> str:
        pointer = asset(checked_path(root, relative), relative)
        remote = self._remote(repo_id, repo_type, [pointer], head)
        if not self._matches(root, pointer, remote.get(relative)):
            result = self.api.upload_file(repo_id=repo_id, repo_type=repo_type,
                path_or_fileobj=checked_path(root, relative), path_in_repo=relative,
                parent_commit=head, commit_message=f"Publish verified PBISC {repo_type} {relative}")
            head = str(result.oid)
        self._verify_remote(repo_id, repo_type, root, [pointer], head)
        return head

    def _completed_revision(self, repo_id: str, repo_type: str, tag: str, root: Path,
                            entries: Sequence[dict[str, Any]]) -> str | None:
        info = self._optional_info(repo_id, repo_type, tag)
        if info is None:
            return None
        self._verify_remote(repo_id, repo_type, root, entries, info.sha)
        self._verify_remote(repo_id, repo_type, root, [asset(root / "release.json", "release.json")], info.sha)
        return str(info.sha)

    def _bind_model(self, data_revision: str) -> list[dict[str, Any]]:
        options = self.options
        from pbisc.inference.bundle import verify_bundle
        from pbisc.inference.export import export_checkpoint
        exporter = self.exporter or export_checkpoint
        verifier = self.bundle_verifier or verify_bundle
        root = options.bound_model_dir
        root.mkdir(parents=True, exist_ok=True)
        bundle = root / "variants" / VARIANT
        checkpoint = options.model_source / "training/paper-2k-e3/resume.pt"
        checkpoint_sha = file_hash(checkpoint)
        source_provenance = read_json(checkpoint.parent / "provenance.json")
        if source_provenance.get("checkpoint_sha256") != checkpoint_sha:
            raise ValueError("preserved resume checkpoint differs from its original provenance SHA256")
        if bundle.exists():
            verifier(bundle)
            provenance = read_json(bundle / "provenance.json")
            expected = {"code_revision": options.code_revision, "data_revision": data_revision,
                        "data_repo": DATA_REPO, "source_checkpoint_sha256": checkpoint_sha,
                        "release_status": "revision-bound", "publishable": True}
            if any(provenance.get(key) != value for key, value in expected.items()):
                raise ValueError("existing bound model is immutable and has different provenance; choose a new --bound-model-dir")
        else:
            exporter(checkpoint, bundle, gene_panel=options.dataset_dir / "source/metadata/var.parquet",
                     trusted_local_checkpoint=True, weights="ema", variant=VARIANT,
                     code_revision=options.code_revision, data_revision=data_revision, data_repo=DATA_REPO,
                     data_manifest=options.dataset_dir / "release.json", local_candidate=False)
            verifier(bundle)
        manifest = read_json(bundle / "manifest.json")
        entries = []
        for name, entry in manifest["files"].items():
            relative = f"variants/{VARIANT}/{name}"
            path = checked_path(root, relative)
            if path.stat().st_size != entry["size"] or file_hash(path) != entry["sha256"]:
                raise ValueError(f"bound model manifest mismatch: {relative}")
            entries.append({"path": relative, "size_bytes": entry["size"], "sha256": entry["sha256"]})
        entries.append(asset(bundle / "manifest.json", f"variants/{VARIANT}/manifest.json"))
        for name in TRAINING_FILES:
            relative = f"training/paper-2k-e3/{name}"
            original = checked_path(options.model_source, relative)
            target = checked_path(root, relative)
            expected = asset(original, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.stat().st_size != expected["size_bytes"] or file_hash(target) != expected["sha256"]:
                    raise ValueError(f"conflicting immutable training asset: {relative}")
            else:
                temporary = target.with_suffix(target.suffix + ".partial")
                shutil.copyfile(original, temporary)
                if file_hash(temporary) != expected["sha256"]:
                    raise ValueError("training source changed while copying")
                temporary.replace(target)
            entries.append(expected)
        registry = {"schema_version": "pbisc.model_release.v1", "default_variant": VARIANT,
                    "variants": {VARIANT: {"path": f"variants/{VARIANT}", "manifest_sha256": file_hash(bundle / "manifest.json")}},
                    "code_revision": options.code_revision, "data_repo": DATA_REPO, "data_revision": data_revision}
        if (root / "release.json").exists() and read_json(root / "release.json") != registry:
            raise ValueError("refusing to overwrite a conflicting immutable model registry")
        write_json(root / "release.json", registry)
        return sorted(entries, key=lambda item: item["path"])

    def _card(self, card: Path | None, root: Path) -> bool:
        if card is None:
            return False
        target = root / "README.md"
        if card.resolve() != target.resolve():
            contents = card.read_bytes()
            temporary = target.with_suffix(".md.partial")
            temporary.write_bytes(contents)
            temporary.replace(target)
        return True

    def preflight(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        options = self.options
        if not 1 <= options.batch_size <= 100:
            raise ValueError("batch size must be between 1 and 100")
        validate_code_revision(options.code_revision)
        source, bound, data = (path.resolve() for path in (options.model_source, options.bound_model_dir, options.dataset_dir))
        if (bound.is_relative_to(source) or source.is_relative_to(bound)
                or bound.is_relative_to(data) or data.is_relative_to(bound)):
            raise ValueError("bound model directory must be separate from both source model and dataset directories")
        for path in (options.dataset_dir, options.model_source, options.bound_model_dir):
            if options.state_dir.resolve().is_relative_to(path.resolve()):
                raise ValueError("publisher state must be outside every upload/source directory")
        for name in TRAINING_FILES:
            if not (options.model_source / "training/paper-2k-e3" / name).is_file():
                raise ValueError(f"missing preserved training file: {name}")
        for card in (options.dataset_card, options.model_card):
            if card is not None and not card.is_file():
                raise ValueError(f"missing repository card: {card}")
        return validate_dataset(options.dataset_dir)

    def dry_run(self) -> dict[str, Any]:
        release, entries = self.preflight()
        return {"dry_run": True, "remote_changes": False, "data_repo": DATA_REPO,
                "dataset_visibility": "private-required", "assets": len(entries),
                "bytes": sum(a["size_bytes"] for a in entries), "shards": len(release["shards"]),
                "batch_size": self.options.batch_size, "code_revision": self.options.code_revision,
                "order": ["auth and privacy checks", "preserve legacy model tag", "dataset assets",
                          "dataset release.json and immutable tag", "revision-bound model export",
                          "model assets", "model release.json and immutable tag"],
                "local_validation": "manifest completeness, paths, sizes; hashes checked before each new upload"}

    def run(self) -> dict[str, Any]:
        account = check_auth(self.api)  # Always before local exports or remote mutations.
        release, entries = self.preflight()
        model_info = self.api.repo_info(MODEL_REPO, repo_type="model")
        visibility = {"private": model_info.private, "gated": model_info.gated}
        if self.options.model_card is not None:
            import yaml
            text = self.options.model_card.read_text()
            frontmatter = yaml.safe_load(text.split("---", 2)[1]) if text.startswith("---\n") else {}
            for key in ("private", "gated"):
                if isinstance(frontmatter, dict) and key in frontmatter and frontmatter[key] != visibility[key]:
                    raise ValueError(f"model card must preserve the existing {key} setting")
        self.api.repo_info(MODEL_REPO, repo_type="model", revision=LEGACY_REVISION)
        dataset_info = self._optional_info(DATA_REPO, "dataset")
        if dataset_info is not None and dataset_info.private is not True:
            raise ValueError("existing PBISC-data is not private; refusing publication without changing visibility")
        options = self.options
        options.state_dir.mkdir(parents=True, exist_ok=True)
        with (options.state_dir / "publisher.lock").open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            state_path = options.state_dir / "status.json"
            expected = {"dataset_release_sha256": file_hash(options.dataset_dir / "release.json"),
                        "code_revision": options.code_revision, "model_visibility": visibility}
            self.state = read_json(state_path) if state_path.exists() else {**expected, "status": "STARTING"}
            if any(self.state.get(key) != value for key, value in expected.items()):
                raise ValueError("publisher state belongs to another dataset/code/visibility; preserve it and choose another state directory")
            self.event("authenticated", account=account)
            self.save_state()
            try:
                self._tag(MODEL_REPO, "model", LEGACY_TAG, LEGACY_REVISION)
                if dataset_info is None:
                    self.api.create_repo(DATA_REPO, repo_type="dataset", private=True, exist_ok=False)
                if self.api.repo_info(DATA_REPO, repo_type="dataset").private is not True:
                    raise RuntimeError("dataset privacy check failed before upload")
                has_data_card = self._card(options.dataset_card, options.dataset_dir)
                tagged_data_entries = entries + ([asset(options.dataset_dir / "README.md", "README.md")] if has_data_card else [])
                data_revision = self._completed_revision(DATA_REPO, "dataset", options.data_tag, options.dataset_dir, tagged_data_entries)
                if data_revision is None:
                    head = self._upload_assets(DATA_REPO, "dataset", options.dataset_dir, entries)
                    if has_data_card:
                        head = self._publish_pointer(DATA_REPO, "dataset", options.dataset_dir, "README.md", head)
                    self._verify_remote(DATA_REPO, "dataset", options.dataset_dir, entries, head)
                    data_revision = self._publish_pointer(DATA_REPO, "dataset", options.dataset_dir, "release.json", head)
                    self._verify_remote(DATA_REPO, "dataset", options.dataset_dir, entries, data_revision)
                    self._tag(DATA_REPO, "dataset", options.data_tag, data_revision)
                self.state.update(data_revision=data_revision, status="DATASET_VERIFIED")
                self.save_state()
                self.event("dataset_verified", revision=data_revision)
                model_entries = self._bind_model(data_revision)
                has_model_card = self._card(options.model_card, options.bound_model_dir)
                tagged_model_entries = model_entries + ([asset(options.bound_model_dir / "README.md", "README.md")] if has_model_card else [])
                model_revision = self._completed_revision(MODEL_REPO, "model", options.model_tag, options.bound_model_dir, tagged_model_entries)
                if model_revision is None:
                    head = self._upload_assets(MODEL_REPO, "model", options.bound_model_dir, model_entries)
                    if has_model_card:
                        head = self._publish_pointer(MODEL_REPO, "model", options.bound_model_dir, "README.md", head)
                    self._verify_remote(MODEL_REPO, "model", options.bound_model_dir, model_entries, head)
                    model_revision = self._publish_pointer(MODEL_REPO, "model", options.bound_model_dir, "release.json", head)
                    self._verify_remote(MODEL_REPO, "model", options.bound_model_dir, model_entries, model_revision)
                    self._tag(MODEL_REPO, "model", options.model_tag, model_revision)
                final = self.api.repo_info(MODEL_REPO, repo_type="model")
                if {"private": final.private, "gated": final.gated} != visibility:
                    raise RuntimeError("model visibility/gate changed externally; publication receipt withheld")
                if self.api.repo_info(DATA_REPO, repo_type="dataset").private is not True:
                    raise RuntimeError("dataset visibility changed externally; publication receipt withheld")
                self.state.update(status="COMPLETE", model_revision=model_revision,
                                  default_variant=VARIANT, model_repo=MODEL_REPO, data_repo=DATA_REPO)
                self.save_state()
                self.event("release_complete", data_revision=data_revision, model_revision=model_revision)
                return dict(self.state)
            except Exception as error:
                self.state.update(status="FAILED_PRESERVED", error_type=type(error).__name__, error=sanitize_error(error))
                self.save_state()
                self.event("failed_preserved", error_type=type(error).__name__, error=sanitize_error(error))
                raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-auth", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    for name in ("dataset-dir", "model-source", "bound-model-dir", "state-dir", "dataset-card", "model-card"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--code-revision")
    parser.add_argument("--batch-size", type=int, default=50)
    args = parser.parse_args(argv)
    api = HfApi()
    try:
        if args.check_auth:
            print(json.dumps({"authenticated": True, "account": check_auth(api), "remote_changes": False}))
            return 0
        for name in ("dataset_dir", "model_source", "bound_model_dir", "state_dir", "code_revision"):
            if getattr(args, name) is None:
                parser.error("publication/dry-run requires --" + name.replace("_", "-"))
        options = Options(**{name: getattr(args, name) for name in Options.__dataclass_fields__ if hasattr(args, name)})
        publisher = Publisher(api, options)
        print(json.dumps(publisher.dry_run() if args.dry_run else publisher.run(), indent=2))
        return 0
    except AuthenticationRequired as error:
        print(json.dumps({"status": "AUTHENTICATION_REQUIRED", "authenticated": False,
                          "remote_changes_this_invocation": False, "publication_attempted": False}))
        print(sanitize_error(error), file=sys.stderr)
        return 1
    except Exception as error:
        print(f"{type(error).__name__}: {sanitize_error(error)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
