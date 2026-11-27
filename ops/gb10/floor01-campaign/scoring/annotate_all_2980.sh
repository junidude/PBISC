#!/usr/bin/env bash
# Annotate EVERY 2,980-gene benchmark query with ONE frozen scANVI (runs/aifi_scanvi_2980_v1).
#
# CPU only (prediction; zero query-training epochs).  Runs after the coordinator's GPU
# training has written runs/aifi_scanvi_2980_v1/status.json state=complete.
#
#   annotate_all_2980.sh                 # all queries_2980/*.h5ad
#   annotate_all_2980.sh truth_target    # a subset (names = query basenames)
#   DRY_RUN=1 annotate_all_2980.sh       # print the exact commands only
#   FORCE=1 ...                          # re-annotate sets that already have labels.parquet
#
# Output per set: analysis/scsemi_benchmark_diffusion_20260913/labels_scanvi2980/<set>/
#   labels.parquet, labels.manifest.json, soft_probabilities_l2.parquet, probabilities_l1.parquet
# labels.parquet schema = evaluate_generated_vs_truth.py's (sample_id, group, source,
# cell_index, celltype_l1_pred in PBMC5+Other, label_confidence, aifi_l1, aifi_l2, ...);
# labels.manifest.json carries the 6-way label list and target_truth_used_for_fitting=false,
# so the evaluator is run with --labels-from-manifest.  Truth sets are RE-annotated here too.
set -euo pipefail

PLAN=/home/sj_server_1/PBISC/immun-pbmc-fm/model_8_sparse_data_diffusion/plans/aifi_scanvi_rebuild_20260916
PY=${PY:-/home/sj_server_1/miniforge3/envs/scanvi/bin/python}
RUN=${RUN:-$PLAN/runs/aifi_scanvi_2980_v1}
MODEL=$RUN/scanvi_model
QUERIES=${QUERIES:-$PLAN/queries_2980}
OUT_ROOT=${OUT_ROOT:-/home/sj_server_1/PBISC/immun-pbmc-fm/model_8_sparse_data_diffusion/analysis/scsemi_benchmark_diffusion_20260913/labels_scanvi2980}
DATASET_ID=004_A_GSE135779_SLE_PBMC
SPLIT=primary_kmeans
BATCH_PREFIX=${DATASET_ID}_
SEED=20260916
THREADS=${THREADS:-8}
DRY_RUN=${DRY_RUN:-0}
FORCE=${FORCE:-0}
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS

# ---- preflight ------------------------------------------------------------------------
if [[ "$DRY_RUN" != "1" ]]; then
  [[ -f "$MODEL/model.pt" ]] || { echo "no trained model at $MODEL (coordinator: launch_train.sh 2980)" >&2; exit 1; }
  state=$(python3 -c "import json;print(json.load(open('$RUN/status.json'))['state'])" 2>/dev/null || echo missing)
  [[ "$state" == "complete" ]] || { echo "run $RUN is not complete (status=$state)" >&2; exit 1; }
fi
[[ -f "$QUERIES/queries_manifest.json" ]] || { echo "no queries manifest in $QUERIES (run build_benchmark_queries.py)" >&2; exit 1; }

if [[ $# -gt 0 ]]; then
  sets=("$@")
else
  mapfile -t sets < <(python3 - "$QUERIES/queries_manifest.json" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
for name, e in m["sets"].items():
    if e.get("status") == "built":
        print(name)
EOF
)
fi
[[ ${#sets[@]} -gt 0 ]] || { echo "no built query sets in $QUERIES/queries_manifest.json" >&2; exit 1; }

[[ "$DRY_RUN" == "1" ]] || mkdir -p "$OUT_ROOT" "$PLAN/logs"
echo "model=$MODEL"
echo "sets=${sets[*]}"

for set in "${sets[@]}"; do
  query=$QUERIES/$set.h5ad
  out=$OUT_ROOT/$set
  [[ -f "$query" ]] || { echo "[$set] query missing: $query" >&2; exit 1; }
  if [[ -f "$out/labels.parquet" && "$FORCE" != "1" ]]; then
    echo "[$set] labels exist at $out (FORCE=1 to redo)"; continue
  fi
  log=$PLAN/logs/annotate_2980_${set}_$(date +%Y%m%dT%H%M%S).log
  cmd=("$PY" -u "$PLAN/predict_scanvi.py"
       --model-dir "$MODEL"
       --query "$query"
       --out-dir "$out"
       --method-name "$set"
       --dataset-id "$DATASET_ID" --split "$SPLIT"
       --sample-id-col sample_id --batch-key-col batch_key --batch-prefix "$BATCH_PREFIX"
       --seed "$SEED" --device cpu --num-threads "$THREADS" --eval-batch-size 2048)
  echo "[$set] ${cmd[*]}"
  if [[ "$DRY_RUN" == "1" ]]; then continue; fi
  mkdir -p "$out"
  "${cmd[@]}" 2>&1 | tee "$log"
  python3 - "$out/labels.manifest.json" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
gs = m["gene_space"]
assert gs["model_genes_missing_from_query_zero_padded"] == 0, "zero-padding happened; the query panel does not cover the model"
assert m["evaluator_aligned"] is True, "output is not evaluator-aligned (subset?)"
print(f"OK {m['method']}: {m['n_cells']} cells, model genes {gs['model_genes']}, dropped query genes {gs['query_genes_outside_model_dropped']}, labels {m['label_counts']['celltype_l1_pred']}")
EOF
done
echo "done -> $OUT_ROOT"
