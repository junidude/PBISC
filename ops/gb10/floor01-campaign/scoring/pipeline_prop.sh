#!/usr/bin/env bash
# Benchmark the proportion-hint run (6K 1x + hint) at one epoch with predicted and oracle hints:
# generation (CPU, gen_prop.sh) -> centroid labels -> restricted metrics against the current merged reference
# (merged13 if the 4x E6-E8 pipeline finished, else merged10) -> merged reference incl. the prop sets -> scANVI
# queries/labels/eval/reports. CPU only, threads 4, nice 10 (the prop trainer keeps the GPU/loader cores).
#   usage: pipeline_prop.sh <epoch>
set -euo pipefail
M8=/home/sj_server_1/PBISC/immun-pbmc-fm/model_8_sparse_data_diffusion
A=$M8/analysis/scsemi_benchmark_diffusion_20260913
PLAN=$M8/plans/aifi_scanvi_rebuild_20260916
BULK2SC=/home/sj_server_1/PBISC/immun-pbmc-fm/bulk2sc-paper
BENCH=$BULK2SC/results/scsemiprofiler_vs_pbisc_heldout_20260629
SLE=$BENCH/inputs/004_A_GSE135779_SLE_PBMC/primary_kmeans
GENES_TSV=/home/sj_server_1/gblee/rna_llm/datasets/raw/GSE135779/GSE135779_genes.tsv.gz
CXG="nice -n 10 /home/sj_server_1/miniforge3/envs/cxg_corpus/bin/python"
SCV=/home/sj_server_1/miniforge3/envs/scanvi/bin/python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
e="${1:?epoch}"
# TAG_PREFIX selects the read-out variant of the proportion arm: "prop" is the thresholded one this
# pipeline was written for, "propbern" the drawn one. Both share the _pred/_oracle pair shape, which
# is the only thing this pipeline cares about, so they share it.
PREFIX="${TAG_PREFIX:-prop}"
TAGS="${PREFIX}_e${e}_pred ${PREFIX}_e${e}_oracle"
OUT_TAG="${PREFIX}_e${e}"
rm -f "$A/DONE_$OUT_TAG" "$A/FAILED_$OUT_TAG"
trap 'echo "FAILED at line $LINENO" > "$A/FAILED_'"$OUT_TAG"'"' ERR
log() { echo "=== $(date -u +%FT%TZ) $*"; }

# ---- 0. generation (skipped for sets that already carry a receipt) -------------------------
need=0; for t in $TAGS; do grep -q '"output_sha256"' "$A/generated_${t}.log" 2>/dev/null || need=1; done
if (( need )); then
  # gen_prop.sh only produces the thresholded read-out, so any other variant must arrive sampled
  [[ "$PREFIX" == "prop" ]] || { echo "missing receipts for $TAGS and gen_prop.sh cannot produce the $PREFIX read-out" >&2; false; }
  log "generation E${e} pred+oracle"; nice -n 10 bash "$A/gen_prop.sh" "$e"
fi
for t in $TAGS; do
  want=$(python3 -c "import json;print(json.load(open('$A/generated_${t}.log'))['output_sha256'])")
  have=$(sha256sum "$A/generated_${t}.npz" | cut -d' ' -f1)
  [[ "$want" == "$have" ]] || { echo "sha mismatch $t" >&2; false; }
  log "$t NPZ verified $have"
done

# ---- 1. centroid label transfer + reuse manifest -----------------------------------------
for t in $TAGS; do
  out=$A/labels/diffusion_${t}
  if [[ ! -f "$out/representative_label_transfer/labels.parquet" ]]; then
    mkdir -p "$out"; log "label transfer $t"
    $CXG "$BULK2SC/scripts/label_transfer_representative_centroid.py" \
      --representative-sc "$SLE/representative_sc.h5ad" --generated "$A/generated_${t}.npz" \
      --out-root "$out" --scheme both --dataset-id 004_A_GSE135779_SLE_PBMC --split primary_kmeans \
      --method diffusion_${t} --input-manifest "$SLE/input_manifest.json" --genes-tsv "$GENES_TSV" \
      --npz-matrix-key generated_counts > "$out/label_transfer_${t}.log" 2>&1
  fi
  $CXG - "$A" "$t" <<'PY'
import hashlib, json, sys, os, numpy as np
A, t = sys.argv[1], sys.argv[2]
new = np.load(f"{A}/generated_{t}.npz", allow_pickle=True); ref = np.load(f"{A}/generated_6k_e4.npz", allow_pickle=True)
def sha(a): return hashlib.sha256("\n".join(map(str, a)).encode()).hexdigest()
eq = {k: bool(np.array_equal(new[k], ref[k])) for k in ("gene_ids", "bulk_index", "sample_ids", "gene_symbols")}
assert all(eq.values()), eq
out = f"{A}/labels/diffusion_{t}"
for d in ("restricted_scSemiProfiler", "restricted_PBISC_VAE"):
    link = os.path.join(out, d)
    if not os.path.islink(link): os.symlink(f"../diffusion_6k_e4/{d}", link)
rec = json.load(open(f"{A}/generated_{t}.log"))
json.dump({"reused_from": f"{A}/labels/diffusion_6k_e4", "reused_dirs": ["restricted_scSemiProfiler", "restricted_PBISC_VAE"],
           "mechanism": "relative symlinks ../diffusion_6k_e4/<dir>",
           "why_valid": f"generated_{t}.npz carries identical gene_ids (values and order) to generated_6k_e4.npz.",
           f"gene_ids_sha256_{t}": sha(new["gene_ids"]), "gene_ids_sha256_6k": sha(ref["gene_ids"]), **{f"{k}_equal": v for k, v in eq.items()},
           "n_gene_ids": int(new["gene_ids"].size), "restricted_genes": 2980, f"checkpoint_sha256": rec["checkpoint_sha256"],
           "proportion_hint": rec.get("proportion_hint")}, open(f"{out}/reuse_manifest.json", "w"), indent=2)
print("reuse manifest written", out)
PY
done

# ---- 2. restricted metrics against the current merged reference -------------------------
if [[ -f "$A/metrics/summary_tidy_merged13.csv" ]]; then BASE=merged13; else BASE=merged10; fi
log "restricted metrics with_$OUT_TAG (base $BASE)"
$CXG "$A/run_restricted_metrics_extra.py" --new-tags $TAGS --out-tag "$OUT_TAG" \
  --base-dir "$A/metrics/panel_6k_e4_2980genes_$BASE" --base-tidy "$A/metrics/summary_tidy_$BASE.csv" \
  > "$A/run_restricted_metrics_with_$OUT_TAG.log" 2>&1
grep -q '"PASSED": true' "$A/metrics/panel_6k_e4_2980genes_with_$OUT_TAG/reproduction_gate.json"
log "gate PASSED"
MERGED="${BASE}_$OUT_TAG"
$CXG "$A/build_merged_reference.py" \
  --base-dir "$A/metrics/panel_6k_e4_2980genes_$BASE" --base-tidy "$A/metrics/summary_tidy_$BASE.csv" \
  --new-dir "$A/metrics/panel_6k_e4_2980genes_with_$OUT_TAG" --new-tidy "$A/metrics/summary_tidy_with_$OUT_TAG.csv" \
  --out-dir "$A/metrics/panel_6k_e4_2980genes_$MERGED" --out-tidy "$A/metrics/summary_tidy_$MERGED.csv" \
  --methods $(for t in $TAGS; do echo -n "diffusion_$t "; done) > "$A/build_$MERGED.log" 2>&1

# ---- 3. scANVI -------------------------------------------------------------------------
SETS=$(for t in $TAGS; do echo -n "diffusion_$t "; done)
log "scANVI queries"
nice -n 10 "$SCV" "$PLAN/build_benchmark_queries.py" --sets $SETS --verify-reproducibility >> "$PLAN/queries_2980/build_benchmark_queries.log" 2>&1
log "scANVI annotate"
nice -n 10 "$PLAN/annotate_all_2980.sh" $SETS > "$PLAN/logs/annotate_$OUT_TAG.log" 2>&1
log "scANVI evaluate (all sets)"
nice -n 10 "$PLAN/evaluate_all_2980.sh" > "$PLAN/logs/evaluate_all_$OUT_TAG.log" 2>&1
log "scANVI reports"
$CXG "$PLAN/report_scanvi2980.py" --legacy-dir "$A/metrics/panel_6k_e4_2980genes_$MERGED/pbmc5" --legacy-tidy "$A/metrics/summary_tidy_$MERGED.csv" > "$PLAN/logs/report_$OUT_TAG.log" 2>&1
$CXG "$PLAN/report_scanvi2980_extra.py" --centroid-tidy "$A/metrics/summary_tidy_$MERGED.csv" > "$PLAN/logs/report_extra_$OUT_TAG.log" 2>&1
log "ALL DONE"
date -u +%FT%TZ > "$A/DONE_$OUT_TAG"
