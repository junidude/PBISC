# Publish the prepared release

`scripts/publish_release.py` publishes the complete training dataset first, then
exports and publishes a new model bundle bound to that dataset's immutable Hub
commit and the supplied GitHub implementation commit. It does not train a model,
change access settings, delete legacy files, purchase storage, or switch to public
storage if private capacity is insufficient.

The prepared dataset contains 432 count archives and 1,346 checksum-listed assets
(111,510,563,626 bytes before repository cards). Account capacity must support this
private upload plus the model files. Any authentication, permission, quota, or
network failure stops the publisher; completed remote assets and local receipts
are retained for a later retry.

## Authentication and preview

Use the Python environment containing the pinned `huggingface_hub==0.36.0` client.
The `hf` executable need not be on your default PATH:

```bash
/home/sj_server_1/PBISC/release-staging/.venv/bin/python -c \
  'from huggingface_hub import login; login()'

/home/sj_server_1/PBISC/release-staging/.venv/bin/python \
  scripts/publish_release.py --check-auth
```

Log in as `junidude14` with the needed repository write permission. Supply the
credential through the interactive login prompt; never place it in commands,
configuration files, receipts, or a Git commit. `--check-auth` is read only and
prints the account name, not credentials. A failed check prints
`AUTHENTICATION_REQUIRED`, `publication_attempted: false`, and
`remote_changes_this_invocation: false`. It does not create publication state.

Commit and push the final implementation before publishing. `--code-revision`
must identify an existing local commit containing the current package and
publisher; a legacy commit or a working tree with different implementation files
is rejected.

```bash
PBISC_CODE_REVISION=$(git rev-parse HEAD)
/home/sj_server_1/PBISC/release-staging/.venv/bin/python \
  scripts/publish_release.py \
  --dataset-dir /home/sj_server_1/PBISC/release-staging/datasets/data-v1 \
  --model-source /home/sj_server_1/PBISC/release-staging/models/diffusion-v1 \
  --bound-model-dir /home/sj_server_1/PBISC/release-staging/models/diffusion-v1-bound \
  --state-dir /home/sj_server_1/PBISC/release-staging/publication/data-v1 \
  --code-revision "$PBISC_CODE_REVISION" \
  --batch-size 50 \
  --dry-run
```

A dry run requires no login, makes no remote calls, and creates no output bundles.
It checks manifest completeness, selected paths, file sizes, and committed code.
It does not repeat the 111 GB content-hash sweep. Each pending file's SHA256 is
checked before its actual upload.

Use a fresh, separate `--bound-model-dir`. The existing `diffusion-v1` folder is
the preserved model source, including `training/paper-2k-e3/resume.pt`. Its local
candidate bundle cannot be published as a revision-bound model. After the data
revision is known, the publisher calls the model exporter with that exact SHA,
the supplied code commit, the dataset's canonical gene table, and the original
EMA checkpoint. Existing matching bound bundles are verified and reused;
conflicting bundles are never overwritten.

## Publication and restart

Run the same command without `--dry-run` to publish. Optional
`--dataset-card PATH` and `--model-card PATH` supply reviewed repository README
files. A supplied model card cannot change the existing `private` or `gated`
setting. A completed immutable release with a different card fails comparison
rather than silently replacing the tag.

The publisher performs these steps:

1. Verify login, complete local dataset, committed implementation, and repository
   access. Refuse an existing public `junidude14/PBISC-data`.
2. Preserve model revision `b1b84d60ea084bcd12fb14747d3dc485fb61ec53` under
   `legacy-pre-diffusion-20260916`. Existing conflicting tags are never moved.
3. Create the dataset privately if absent. Upload only `release.json`'s explicit
   asset allowlist in batches of at most 50 by default. `.export/`, local logs,
   unlisted files, and partial files are excluded.
4. Verify every remote asset using its LFS SHA256 or, for regular Git files, its
   Git blob SHA1 against the locally SHA256-verified file. Publish the dataset's
   `release.json` only after all its assets pass. Pin the resulting commit with
   `data-v1`.
5. Export `variants/paper-2k-e3-ema` using the pinned dataset revision. Include the
   original resume checkpoint, effective configuration, data-contract record,
   and checkpoint provenance from `training/paper-2k-e3`.
6. Upload and verify model assets. Publish `pbisc.model_release.v1` registry with
   the default variant, variant path, and bundle-manifest SHA256. Pin the complete
   model commit with `diffusion-v1`; verify visibility and gate remain unchanged.

Every upload commit uses the observed parent commit, so conflicting concurrent
repository edits fail instead of being overwritten. Other legacy model files,
including the old `code/` directory, remain available.

Publisher `status.json`, `events.jsonl`, and `publisher.lock` live exclusively in
`--state-dir`, which must be outside upload directories. Events are append only;
status updates are atomic. A failure records `FAILED_PRESERVED`. Repeating the
same command checks remote hashes before skipping completed files and resumes
pending batches. It does not trust the local progress counter as proof of remote
completion. Completed release tags resolve to immutable commits and are verified
on rerun.

A successful `status.json` contains `status: COMPLETE`, `code_revision`,
`data_revision`, `model_revision`, repository IDs, and the default variant. These
full SHAs are the inputs for the final GitHub release lock. A local candidate,
dry run, authentication check, or partial upload is not a published release.
