#!/usr/bin/env python3
"""Create explicit, sample-bounded recipes covering unseen TRAIN cells once.

Reads a completed metadata-only coverage audit, never count matrices or model
weights. Original sealed recipes are untouched. Top-up identities are explicit
source coordinates and must not be redrawn through Model7's random sampler.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np


POLICY = "unseen-train-explicit-sample-chunks-greedy-slots-v1"
RECIPE_FIELDS = (
    "recipe_id", "block_id", "sample_key", "dataset_id", "donor_id", "sample_id",
    "platform", "split", "k", "schedule_slot", "topup_start", "topup_stop", "is_topup",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...] | None = None) -> None:
    names = fields if fields is not None else tuple(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def assign_slot(slot_target_cells: list[int], k: int) -> int:
    """Greedy least-added-target-cell slot, with lowest-index deterministic ties."""
    if k < 1 or not slot_target_cells:
        raise ValueError("positive K and at least one slot are required")
    slot = min(range(len(slot_target_cells)), key=lambda i: (slot_target_cells[i], i))
    slot_target_cells[slot] += k
    return slot


def verify_coverage(coverage_dir: Path) -> tuple[dict[str, Any], dict[str, str]]:
    manifest_path = coverage_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    summary = json.loads((coverage_dir / "summary.json").read_text())
    if summary.get("status") != "PASS" or manifest.get("summary") != summary:
        raise ValueError("coverage audit must be complete and its sealed summary must match")
    hashes = {str(manifest_path): sha256_file(manifest_path)}
    for name in ("summary.json", "cell_visits_uint32.npy", "cell_sample_owner_int32.npy",
                 "shard_offsets.csv", "sample_identities.csv"):
        path = coverage_dir / name
        actual = sha256_file(path)
        if manifest.get("artifacts_sha256", {}).get(name) != actual:
            raise ValueError(f"coverage input hash differs: {name}")
        hashes[str(path)] = actual
    return summary, hashes


def validate_topups(
    cell_ids: np.ndarray, recipes: list[dict[str, Any]], visits: np.ndarray,
    owners: np.ndarray, train_owner: np.ndarray, sample_owner: dict[str, int],
    expected_unseen: int, *, chunk_size: int = 1_000_000,
) -> dict[str, Any]:
    """Independently verify exact unseen-train coverage without expression reads."""
    seen = np.zeros(len(visits), dtype=np.bool_)
    next_start = 0
    recipe_ids: set[str] = set()
    for recipe in recipes:
        rid = str(recipe["recipe_id"])
        if rid in recipe_ids:
            raise ValueError("duplicate top-up recipe identity")
        recipe_ids.add(rid)
        start, stop, k = (int(recipe[field]) for field in ("topup_start", "topup_stop", "k"))
        if start != next_start or stop - start != k or not 1 <= k <= 4000:
            raise ValueError("top-up intervals must partition output with actual K=1..4000")
        ids = np.asarray(cell_ids[start:stop])
        if len(ids) != k or ids.min() < 0 or ids.max() >= len(visits):
            raise ValueError("invalid top-up source cell ID")
        if len(np.unique(ids)) != k or np.any(seen[ids]):
            raise ValueError("top-up contains repeated source cells")
        actual_owners = owners[ids]
        if np.any(visits[ids] != 0) or not np.all(train_owner[actual_owners]):
            raise ValueError("top-up includes previously seen or heldout cells")
        if not np.all(actual_owners == sample_owner[str(recipe["sample_key"])]):
            raise ValueError("top-up crosses its sample boundary")
        seen[ids] = True
        next_start = stop
    if next_start != len(cell_ids) or next_start != expected_unseen:
        raise ValueError("top-up size differs from complete unseen-train denominator")
    expected_count = 0
    for start in range(0, len(visits), chunk_size):
        stop = min(len(visits), start + chunk_size)
        expected = (visits[start:stop] == 0) & train_owner[owners[start:stop]]
        expected_count += int(expected.sum())
        if not np.array_equal(seen[start:stop], expected):
            raise ValueError("top-up fails exact unseen-train set equality")
    if expected_count != expected_unseen:
        raise ValueError("coverage summary unseen denominator differs from arrays")
    return {"status": "PASS", "unique_topup_cells": next_start,
            "unseen_train_set_equality": True, "each_unseen_train_cell_exactly_once": True,
            "previously_seen_cells": 0, "nontrain_cells": 0, "duplicate_cells": 0,
            "sample_boundary_violations": 0}


def build_topups(
    coverage_dir: Path, output_dir: Path, *, max_k: int = 4000, slots: int = 16,
    chunk_size: int = 1_000_000,
) -> dict[str, Any]:
    if not 1 <= max_k <= 4000 or slots < 1 or chunk_size < 1:
        raise ValueError("require max_k=1..4000, positive slots and chunk_size")
    coverage_dir, output_dir = coverage_dir.resolve(), output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing existing output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    started = time.monotonic()

    def progress(phase: str, **details: object) -> None:
        record = {"phase": phase, "time_utc": datetime.now(timezone.utc).isoformat(),
                  "elapsed_seconds": round(time.monotonic() - started, 3), **details}
        write_json(output_dir / "progress.json", record)
        line = json.dumps(record, sort_keys=True)
        with (output_dir / "progress.jsonl").open("a") as handle:
            handle.write(line + "\n")
        print(line, flush=True)

    progress("verify_coverage")
    coverage, source_hashes = verify_coverage(coverage_dir)
    samples = read_csv(coverage_dir / "sample_identities.csv")
    samples.sort(key=lambda row: int(row["owner_index"]))
    if [int(row["owner_index"]) for row in samples] != list(range(len(samples))):
        raise ValueError("sample owner IDs must be contiguous and unique")
    sample_owner = {row["sample_key"]: int(row["owner_index"]) for row in samples}
    if len(sample_owner) != len(samples):
        raise ValueError("sample keys must be unique")
    train_owner = np.array([row["split"] == "train" for row in samples], dtype=np.bool_)
    visits = np.load(coverage_dir / "cell_visits_uint32.npy", mmap_mode="r", allow_pickle=False)
    owners = np.load(coverage_dir / "cell_sample_owner_int32.npy", mmap_mode="r", allow_pickle=False)
    if visits.ndim != 1 or owners.shape != visits.shape or visits.dtype != np.dtype("uint32") or owners.dtype != np.dtype("int32"):
        raise ValueError("coverage arrays must be aligned uint32 visits / int32 owners")
    if len(visits) != int(coverage["source_cells_all_splits"]):
        raise ValueError("coverage source cell count differs")
    shards = read_csv(coverage_dir / "shard_offsets.csv")
    next_offset = 0
    shard_ids: set[str] = set()
    for shard in shards:
        if int(shard["global_offset"]) != next_offset or int(shard["n_cells"]) < 1 or shard["shard_id"] in shard_ids:
            raise ValueError("shard source coordinates must be unique and contiguous")
        shard_ids.add(shard["shard_id"])
        next_offset += int(shard["n_cells"])
    if next_offset != len(visits):
        raise ValueError("shard source coordinates fail to cover source universe")
    expected_unseen = int(coverage["train_universe"]["never_visited_cells"])
    if expected_unseen < 0 or slots != int(coverage["schedule_slots"]):
        raise ValueError("invalid unseen count or slot count differs from original schedule")
    by_owner: dict[int, list[np.ndarray]] = defaultdict(list)
    selected_count = 0
    for start in range(0, len(visits), chunk_size):
        stop = min(len(visits), start + chunk_size)
        chunk_owners = owners[start:stop]
        if chunk_owners.size and (chunk_owners.min() < 0 or chunk_owners.max() >= len(samples)):
            raise ValueError("coverage owner ID outside sample identity table")
        selected = np.flatnonzero((visits[start:stop] == 0) & train_owner[chunk_owners])
        selected_owners = chunk_owners[selected]
        for owner in np.unique(selected_owners):
            by_owner[int(owner)].append((selected[selected_owners == owner] + start).astype("<i8", copy=False))
        selected_count += len(selected)
        progress("scan_unseen_train", source_cells_scanned=stop, source_cells_total=len(visits), unseen_train_selected=selected_count)
    if selected_count != expected_unseen:
        raise ValueError("unseen train selection differs from coverage summary")
    output_ids = np.lib.format.open_memmap(output_dir / "topup_cell_ids.npy", mode="w+", dtype="<i8", shape=(expected_unseen,))
    slot_target_cells, slot_recipe_counts = [0] * slots, [0] * slots
    recipes, sample_summaries = [], []
    cursor = 0
    for owner in sorted(by_owner, key=lambda i: samples[i]["sample_key"]):
        sample = samples[owner]
        ids = np.concatenate(by_owner[owner])
        if ids.size > 1 and not np.all(np.diff(ids) > 0):
            raise ValueError("scan did not preserve strictly increasing within-sample identity")
        chunks = 0
        for start in range(0, len(ids), max_k):
            chosen = ids[start:start + max_k]
            k = len(chosen)
            slot = assign_slot(slot_target_cells, k)
            slot_recipe_counts[slot] += 1
            output_ids[cursor:cursor + k] = chosen
            identity_hash = hashlib.sha256(chosen.astype("<i8", copy=False).tobytes()).hexdigest()
            rid = "topup_" + digest_json({"policy": POLICY, "coverage_manifest_sha256": source_hashes[str(coverage_dir / "manifest.json")],
                                         "sample_key": sample["sample_key"], "cell_ids_sha256": identity_hash})[:24]
            recipes.append({"recipe_id": rid, "block_id": f"E2_train_topup_s{slot:03d}_{rid}",
                            **{field: sample[field] for field in ("sample_key", "dataset_id", "donor_id", "sample_id", "platform")},
                            "split": "train", "k": k, "schedule_slot": slot, "topup_start": cursor,
                            "topup_stop": cursor + k, "is_topup": True})
            cursor += k
            chunks += 1
        sample_summaries.append({"sample_key": sample["sample_key"], "dataset_id": sample["dataset_id"],
                                 "platform": sample["platform"], "previously_unseen_cells": len(ids), "topup_recipes": chunks})
        del by_owner[owner]
    output_ids.flush()
    write_csv(output_dir / "topup_recipes.csv", recipes, RECIPE_FIELDS)
    write_csv(output_dir / "topup_sample_coverage.csv", sample_summaries,
              ("sample_key", "dataset_id", "platform", "previously_unseen_cells", "topup_recipes"))
    slot_rows = [{"schedule_slot": slot, "topup_recipes": slot_recipe_counts[slot], "topup_target_cells": slot_target_cells[slot]} for slot in range(slots)]
    write_csv(output_dir / "topup_slot_coverage.csv", slot_rows)
    write_csv(output_dir / "shard_offsets.csv", shards)
    progress("independent_exact_set_validation", topup_recipes=len(recipes), topup_cells=cursor)
    validation = validate_topups(output_ids, recipes, visits, owners, train_owner, sample_owner, expected_unseen, chunk_size=chunk_size)
    if sum(slot_target_cells) != expected_unseen or sum(slot_recipe_counts) != len(recipes):
        raise ValueError("slot totals fail conservation")
    summary = {
        "status": "PASS", "schema_version": "pbisc_sdd.allcell_topup.v1", "policy": POLICY,
        "coverage_dir": str(coverage_dir), "coverage_pool_order_sha256": coverage["pool_order_sha256"],
        "original_recipe_membership_sha256": coverage["recipe_membership_sha256"],
        "original_train_recipes": int(coverage["train_recipes"]),
        "original_target_exposures": int(coverage["train_universe"]["target_exposures"]),
        "topup_recipes": len(recipes), "topup_target_cells": cursor,
        "total_train_recipes_with_topup": int(coverage["train_recipes"]) + len(recipes),
        "total_target_exposures_with_topup": int(coverage["train_universe"]["target_exposures"]) + cursor,
        "train_universe_cells": int(coverage["train_universe"]["universe_cells"]),
        "train_cells_covered_after_topup": int(coverage["train_universe"]["represented_cells"]) + cursor,
        "train_cell_coverage_after_topup": 1.0, "topup_samples": len(sample_summaries),
        "max_k": max_k, "tail_policy": "actual K without duplicate padding, including K below original 250 minimum",
        "schedule_slots": slots, "slot_assignment": "greedy lowest topup target-cell total; ties choose lowest slot index",
        "slot_coverage": slot_rows, "validation": validation,
        "cell_identity": "topup_cell_ids.npy stores global source IDs; shard_offsets.csv maps to shard_id,row_index",
        "pool_policy": "Prime original registered train pools first. Topups use explicit IDs and must not be random-redrawn or require pool reprime.",
        "annotation_fields_read": [], "raw_expression_files_read": [],
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    if summary["train_cells_covered_after_topup"] != summary["train_universe_cells"]:
        raise ValueError("topup does not close train universe coverage")
    write_json(output_dir / "summary.json", summary)
    artifacts = {p.name: sha256_file(p) for p in sorted(output_dir.iterdir()) if p.is_file() and p.name not in ("progress.json", "progress.jsonl")}
    write_json(output_dir / "manifest.json", {
        "schema_version": "pbisc_sdd.allcell_topup.v1", "status": "PASS",
        "cell_ids_path": str(output_dir / "topup_cell_ids.npy"),
        "cell_ids_sha256": artifacts["topup_cell_ids.npy"],
        "recipes_path": str(output_dir / "topup_recipes.csv"),
        "recipes_sha256": artifacts["topup_recipes.csv"],
        "added_target_cells": cursor, "topup_recipes": len(recipes),
        "coverage_summary_sha256": source_hashes[str(coverage_dir / "summary.json")],
        "source_inputs_sha256": source_hashes,
        "source_code_sha256": {str(Path(__file__).resolve()): sha256_file(Path(__file__).resolve())},
        "artifacts_sha256": artifacts, "summary": summary,
    })
    progress("complete", status="PASS", topup_recipes=len(recipes), topup_cells=cursor)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-k", type=int, default=4000)
    parser.add_argument("--slots", type=int, default=16)
    args = parser.parse_args(argv)
    build_topups(args.coverage_dir, args.output_dir, max_k=args.max_k, slots=args.slots)


if __name__ == "__main__":
    main()
