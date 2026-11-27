from __future__ import annotations

from fnmatch import fnmatch
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from requests import Response
from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

from scripts import publish_release as publish


def error_response():
    response = Response()
    response.status_code = 404
    return response


class FakeHub:
    def __init__(self):
        self.serial = 1
        self.writes = []
        self.authenticated = True
        self.fail_after = None
        self.folder_calls = 0
        self.repos = {}
        self.add_repo(publish.MODEL_REPO, private=False, gated="auto", sha=publish.LEGACY_REVISION)

    def add_repo(self, name, private, gated=False, sha=None):
        sha = sha or self.next_sha()
        self.repos[name] = {"private": private, "gated": gated, "head": sha, "snapshots": {sha: {}}, "tags": {}}

    def next_sha(self):
        self.serial += 1
        return f"{self.serial:040x}"

    def whoami(self):
        if not self.authenticated:
            raise RuntimeError("No token hf_SECRET_PRIVATE_VALUE")
        return {"name": "junidude14", "auth": {"secret": "hf_DO_NOT_LOG"}}

    def repo_info(self, repo_id, *, repo_type, revision=None):
        if repo_id not in self.repos:
            raise RepositoryNotFoundError("missing", response=error_response())
        repo = self.repos[repo_id]
        sha = repo["head"] if revision is None else repo["tags"].get(revision, revision)
        if sha not in repo["snapshots"]:
            raise RevisionNotFoundError("missing revision", response=error_response())
        return SimpleNamespace(sha=sha, private=repo["private"], gated=repo["gated"])

    def create_repo(self, repo_id, *, repo_type, private, exist_ok):
        assert repo_id not in self.repos and private is True and not exist_ok
        self.writes.append(("create_repo", repo_type, private))
        self.add_repo(repo_id, private=private)

    def create_tag(self, repo_id, *, repo_type, tag, revision, exist_ok):
        assert not exist_ok
        assert tag not in self.repos[repo_id]["tags"]
        self.repos[repo_id]["tags"][tag] = revision
        self.writes.append(("tag", repo_type, tag, revision))

    def get_paths_info(self, repo_id, paths, *, repo_type, revision):
        snapshot = self.repos[repo_id]["snapshots"][revision]
        rows = []
        for path in paths:
            if path in snapshot:
                value = snapshot[path]
                is_lfs = path.endswith((".tar", ".pt", ".safetensors"))
                git = hashlib.sha1(f"blob {len(value)}\0".encode() + value).hexdigest()
                rows.append(SimpleNamespace(path=path, size=len(value), blob_id=git,
                    lfs=SimpleNamespace(sha256=hashlib.sha256(value).hexdigest()) if is_lfs else None))
        return rows

    def commit(self, repo_id, additions, parent_commit):
        repo = self.repos[repo_id]
        assert parent_commit == repo["head"]
        updated = {**repo["snapshots"][parent_commit], **additions}
        sha = self.next_sha()
        repo["snapshots"][sha] = updated
        repo["head"] = sha
        return SimpleNamespace(oid=sha)

    def upload_folder(self, *, repo_id, repo_type, folder_path, allow_patterns, ignore_patterns, parent_commit, commit_message):
        if self.fail_after is not None and self.folder_calls >= self.fail_after:
            raise RuntimeError("simulated upload outage")
        self.folder_calls += 1
        additions = {}
        for file in Path(folder_path).rglob("*"):
            if file.is_file():
                relative = file.relative_to(folder_path).as_posix()
                if any(fnmatch(relative, pat) for pat in allow_patterns) and not any(fnmatch(relative, pat) for pat in ignore_patterns):
                    additions[relative] = file.read_bytes()
        assert additions and "release.json" not in additions
        assert not any(".export" in name for name in additions)
        self.writes.append(("assets", repo_type, sorted(additions)))
        return self.commit(repo_id, additions, parent_commit)

    def upload_file(self, *, repo_id, repo_type, path_or_fileobj, path_in_repo, parent_commit, commit_message):
        self.writes.append(("pointer", repo_type, path_in_repo))
        return self.commit(repo_id, {path_in_repo: Path(path_or_fileobj).read_bytes()}, parent_commit)


def mock_export(checkpoint, output, **kwargs):
    output.mkdir(parents=True)
    publish.write_json(output / "provenance.json", {"code_revision": kwargs["code_revision"],
        "data_revision": kwargs["data_revision"], "data_repo": kwargs["data_repo"],
        "source_checkpoint_sha256": publish.file_hash(checkpoint), "publishable": True,
        "release_status": "revision-bound"})
    (output / "model.safetensors").write_bytes(b"weights")
    files = {p.name: {"size": p.stat().st_size, "sha256": publish.file_hash(p)} for p in output.iterdir()}
    publish.write_json(output / "manifest.json", {"files": files})
    return output


@pytest.fixture
def options(tmp_path, monkeypatch):
    monkeypatch.setattr(publish, "validate_code_revision", lambda revision: None)
    data, source = tmp_path / "data", tmp_path / "source"
    data.mkdir()
    entries = []
    for relative, value, kind in [("counts/base/one.tar", b"archive", "tar"),
                                  ("counts/base/one.tar.members.json", b"members", "archive_members"),
                                  ("source/metadata/var.parquet", b"genes", "file")]:
        path = data / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
        row = {**publish.asset(path, relative), "kind": kind}
        if kind == "tar":
            row.update(shard_id="one", members_path="counts/base/one.tar.members.json")
        entries.append(row)
    publish.write_json(data / "release.json", {"schema_version": "pbisc.dataset_release.v1", "complete": True,
        "completed_shards": 1, "summary": {"n_shards": 1}, "shards": [{"shard_id": "one"}], "assets": entries})
    (data / ".export").mkdir()
    (data / ".export/secret.json").write_text("must stay local")
    (data / "unlisted.txt").write_text("must stay local")
    (source / "training/paper-2k-e3").mkdir(parents=True)
    for name in publish.TRAINING_FILES:
        (source / "training/paper-2k-e3" / name).write_bytes(b"trusted " + name.encode())
    publish.write_json(source / "training/paper-2k-e3/provenance.json", {
        "checkpoint_sha256": publish.file_hash(source / "training/paper-2k-e3/resume.pt")})
    return publish.Options(data, source, tmp_path / "bound", tmp_path / "state", "c" * 40, batch_size=1)


def publisher(api, options):
    return publish.Publisher(api, options, exporter=mock_export, bundle_verifier=lambda path: None)


def test_missing_auth_does_not_mutate_or_leak_tokens(options):
    api = FakeHub()
    api.authenticated = False
    with pytest.raises(RuntimeError, match="huggingface_hub import login") as caught:
        publisher(api, options).run()
    assert "SECRET" not in str(caught.value)
    assert api.writes == [] and not options.state_dir.exists()


def test_incomplete_dataset_refused_before_remote_mutation(options):
    release = publish.read_json(options.dataset_dir / "release.json")
    release["complete"] = False
    publish.write_json(options.dataset_dir / "release.json", release)
    api = FakeHub()
    with pytest.raises(ValueError, match="complete"):
        publisher(api, options).run()
    assert api.writes == []


def test_existing_public_dataset_refused_without_visibility_changes(options):
    api = FakeHub()
    api.add_repo(publish.DATA_REPO, private=False)
    with pytest.raises(ValueError, match="not private"):
        publisher(api, options).run()
    assert api.writes == []


def test_publish_order_filter_registry_and_immutable_rerun(options):
    api = FakeHub()
    report = publisher(api, options).run()
    assert report["status"] == "COMPLETE"
    data = api.repos[publish.DATA_REPO]
    model = api.repos[publish.MODEL_REPO]
    assert data["private"] is True and model["gated"] == "auto" and model["private"] is False
    assert model["tags"][publish.LEGACY_TAG] == publish.LEGACY_REVISION
    files = data["snapshots"][report["data_revision"]]
    assert ".export/secret.json" not in files and "unlisted.txt" not in files
    pointer_index = api.writes.index(("pointer", "dataset", "release.json"))
    assert all(i < pointer_index for i, row in enumerate(api.writes) if row[:2] == ("assets", "dataset"))
    assert all(i > pointer_index for i, row in enumerate(api.writes) if row[:2] == ("assets", "model"))
    registry = json.loads(model["snapshots"][report["model_revision"]]["release.json"])
    assert registry["schema_version"] == "pbisc.model_release.v1"
    assert registry["default_variant"] == publish.VARIANT
    before = list(api.writes)
    second = publisher(api, options).run()
    assert second["data_revision"] == report["data_revision"]
    assert second["model_revision"] == report["model_revision"]
    assert api.writes == before
    assert "DO_NOT_LOG" not in (options.state_dir / "events.jsonl").read_text()


def test_resume_skips_only_remote_verified_assets(options):
    api = FakeHub()
    api.fail_after = 1
    with pytest.raises(RuntimeError, match="outage"):
        publisher(api, options).run()
    assert ("pointer", "dataset", "release.json") not in api.writes
    assert ("pointer", "model", "release.json") not in api.writes
    first = [row for row in api.writes if row[:2] == ("assets", "dataset")]
    api.fail_after = None
    publisher(api, options).run()
    assert [row for row in api.writes if row == first[0]] == first


def test_remote_conflict_is_not_overwritten(options):
    api = FakeHub()
    api.add_repo(publish.DATA_REPO, private=True)
    repo = api.repos[publish.DATA_REPO]
    repo["snapshots"][repo["head"]]["counts/base/one.tar"] = b"badcopy"
    with pytest.raises(ValueError, match="conflicting immutable asset"):
        publisher(api, options).run()
    assert not any(row[0] in {"assets", "pointer"} for row in api.writes)


def test_allowlist_rejects_hidden_state_even_if_manifest_lists_it(options):
    release = publish.read_json(options.dataset_dir / "release.json")
    release["assets"].append(publish.asset(options.dataset_dir / ".export/secret.json", ".export/secret.json"))
    publish.write_json(options.dataset_dir / "release.json", release)
    with pytest.raises(ValueError, match="hidden"):
        publisher(FakeHub(), options).dry_run()


def test_dry_run_does_not_call_auth_export_or_mutate(options):
    api = FakeHub()
    api.authenticated = False
    assert publisher(api, options).dry_run()["remote_changes"] is False
    assert not api.writes and not options.state_dir.exists() and not options.bound_model_dir.exists()


def test_gate_setting_cannot_be_changed_by_model_card(options):
    card = options.state_dir.parent / "model-card.md"
    card.write_text("---\ngated: false\n---\nModel")
    options.model_card = card
    api = FakeHub()
    with pytest.raises(ValueError, match="preserve.*gated"):
        publisher(api, options).run()
    assert api.writes == []


def test_conflicting_existing_bound_provenance_is_preserved(options):
    api = FakeHub()
    publisher(api, options).run()
    path = options.bound_model_dir / "variants" / publish.VARIANT / "provenance.json"
    provenance = publish.read_json(path)
    provenance["code_revision"] = "e" * 40
    publish.write_json(path, provenance)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="different provenance"):
        publisher(api, options).run()
    assert path.read_bytes() == before


def test_changed_card_is_not_silently_accepted_for_an_immutable_tag(options):
    options.model_card = options.state_dir.parent / "card.md"
    options.model_card.write_text("---\ngated: auto\n---\nFirst card\n")
    api = FakeHub()
    publisher(api, options).run()
    options.model_card.write_text("---\ngated: auto\n---\nChanged card\n")
    with pytest.raises(ValueError, match="remote content mismatch"):
        publisher(api, options).run()
