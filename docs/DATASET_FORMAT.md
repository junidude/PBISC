# PBiSC training dataset transport

PBiSC preserves the existing E2 corpus and its exact row/gene order, sparse values,
measurement masks, donor splits, sample pool `row_indices`, uint64 recipe seeds,
and explicit All-K top-up coordinates. It does not reinterpret fractional values
as raw integer counts or infer donor identity across studies.

The exporter copies the selected metadata byte for byte and streams one
uncompressed deterministic tar archive per referenced CSR Zarr shard. Zarr chunks
are already compressed. It includes the 404 base and 28 overlay shards referenced
by the current source/index contract; unrelated files in the base directory are
not included. Base shards retain Zarr v3; strict overlay shards retain Zarr v2.
A different input corpus is described by its own inventory counts.

```text
release.json                     # checksum-bound transport asset list
relocation.json                  # original roots and portable mappings
source/                          # original source metadata and row-aligned obs
index/                           # original index metadata, pools, splits, recipes
topup/                           # explicit cell IDs and shard/row coordinates
panels/                          # explicitly selected gene panels
conditioner/                     # supplied training conditioner cache
provenance/rights.tsv             # source-level rights status; never invented
provenance/implementations/       # original panel-selection implementation bytes
counts/base/*.tar                 # selected base CSR assets, including masks
counts/overlay/*.tar              # selected strict overlay CSR assets
counts/*/*.tar.members.json       # each original member's size and SHA256
.export/                         # LOCAL receipts/log/lock; do not upload
```

`relocation.json` has schema `pbisc.dataset_relocation.v1`, with
`original_roots`, `relative_roots`, `asset_paths`, and `original_sha256`.
Relative paths are resolved against the relocation file's parent.
`original_sha256` binds the unchanged source manifest, source completion marker,
and index manifest. Original source/corpus fingerprints remain provenance for
unchanged scientific assets; the inventory/release hashes independently bind
transport and relocation. Absolute paths in original manifests are provenance,
not requirements to recreate a server's directory layout.

## Inventory and export

Install PBiSC's training/data dependencies first. Set the paths to the existing
strict source, E2 index, base corpus, and top-up folder:

```bash
pbisc data inventory \
  --source-root /research/e2_full_source \
  --index-root /research/e2_full_index \
  --base-root /research/single-cell-data-block-blood \
  --topup-root /research/topup_v1 \
  --asset /research/conditioner_cache.pt=conditioner/conditioner_cache.pt \
  --asset /research/2k/gene_positions.npy=panels/2k/gene_positions.npy \
  --asset /research/2k/legacy_selection_manifest.v1.json=panels/2k/legacy_selection_manifest.v1.json \
  --asset /research/panel_ladder.py=provenance/implementations/panel_ladder.py \
  --asset /research/coverage_v1/summary.json=provenance/coverage_v1/summary.json \
  --output /staging/inventory.json

pbisc data export --inventory /staging/inventory.json \
  --output /staging/dataset --max-shards 1
```

The inventory traverses directory metadata and Parquet footers, and hashes only
three small manifest files. It reports selected file sizes and source-level
rights placeholders. It does **not** load expression matrices or establish
numerical validity, biological suitability, or redistribution rights.

Export verifies source size/mtime against the inventory, computes per-file and
per-archive SHA256 while streaming, and records each complete asset atomically.
`--max-shards N` bounds new shard archives per invocation. Repeat the same command
to continue. `--metadata-only` prepares metadata without count archives.
Resuming rehashes completed output assets before reuse; allow for this disk I/O.
An incomplete transport has `complete: false` in `release.json`.

Source mutation and corrupt completed assets fail explicitly. Preserve failed
`.partial` files and `.export/events.jsonl` while investigating; after fixing the
cause, the next attempt replaces incomplete temporary files. A filesystem lock
prevents two exporters from writing the same destination concurrently.
The original files are never modified, linked, decoded, or reformatted.

Use the exact `release.json` plus the asset paths it lists as the upload allowlist.
Do not publish `.export/`, inventory source paths, logs, or arbitrary directory
contents through an unrestricted recursive upload. Uploading a private
preservation copy does not establish public redistribution rights. Each study's
rights must be checked separately before changing visibility; no common license
is assigned by the exporter.

## Verify, download, and restore

```bash
pbisc data verify --release-root /staging/dataset
pbisc data restore --release-root /staging/dataset --destination /data/pbisc

pbisc data download --repo-id junidude14/PBISC-data \
  --revision FULL_40_CHARACTER_DATASET_COMMIT_SHA \
  --cache-dir /cache/pbisc-transport --destination /data/pbisc
```

Download requires a full commit SHA and checks every downloaded asset before
restore. Use repeated `--shard-id ID` to fetch/restore a subset of count shards;
all metadata is retained. Unknown or unavailable shards fail. A subset restore
has `complete: false` in `restored.json`; it is not a full training corpus.

Restore verifies archive size/hash and each member size/hash before committing
the extracted member. It rejects traversal, absolute paths, symlinks, hardlinks,
duplicate members, missing members, and unexpected archive contents. The
restored layout adds `base/counts/...` and `source/counts/...` in the exact paths
addressed by `base://` and `strict://` URIs. Original metadata and all arrays remain
byte identical. Training uses the restored `relocation.json` and its asset map.

The transport directory and extracted corpus require separate disk space.
Restoring a complete corpus while keeping transport archives may approximately
double storage. Selective restore can limit this requirement. `verify` checks
transport integrity only; it does not claim biological QC. Hugging Face's dataset
viewer and generic `load_dataset()` do not automatically load these CSR archives.
