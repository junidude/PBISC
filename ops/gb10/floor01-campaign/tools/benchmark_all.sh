#!/usr/bin/env bash
# Score the three 0.1%-floor panels against the held-out SLE cohort on the genes they share.
#
# Queries, annotation and evaluation reuse the benchmark line built for the 2,980-gene panel, with
# three substitutions: the gene list is the 1,006 genes shared by all three new panels, the
# annotator is the one trained on that list, and the generated cells come from this campaign's
# analysis directory. Everything else -- the donors, the Welch tests, the six-type gate, the
# baselines -- is unchanged, so the numbers sit on the same axis as the published ones apart from
# the gene set, which is stated with every result.
#
#   env: PARTS ("16"), TIERS ("2k 6k p15k")
set -uo pipefail
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
M8=/home/sj_server_1/PBISC/immun-pbmc-fm/model_8_sparse_data_diffusion
PLAN=$M8/plans/floor01_campaign_20260923
REBUILD=$M8/plans/aifi_scanvi_rebuild_20260916
A=$M8/analysis/floor01_benchmark_20260923
SCANVI_PY=/home/sj_server_1/miniforge3/envs/scanvi/bin/python
CXG_PY=/home/sj_server_1/miniforge3/envs/cxg_corpus/bin/python
LIST=$PLAN/evaluation_manifest_common.json
QUERIES=$PLAN/queries
LABELS=$A/labels
METRICS=$A/metrics
ANNOT_RUN=$REBUILD/runs/aifi_scanvi_f01common_v1
TIERS="${TIERS:-2k 6k p15k}"; PARTS="${PARTS:-16}"
mkdir -p "$PLAN/logs" "$QUERIES" "$LABELS" "$METRICS"
LOG=$PLAN/logs/benchmark_$(date +%Y%m%dT%H%M%S).log
log() { echo "$(date +%FT%T) [bench] $*" | tee -a "$LOG"; }
N=$($SCANVI_PY -c "import json;print(len(json.load(open('$LIST'))['evaluation_gene_ids']))")

$SCANVI_PY -c "import json,sys;sys.exit(0 if json.load(open('$ANNOT_RUN/status.json'))['state']=='complete' else 1)" 2>/dev/null \
  || { log "ABORT: annotator not complete at $ANNOT_RUN"; exit 1; }

# which sets exist
sets=(truth_target truth_representative scSemiProfiler PBISC-VAE)
for t in $TIERS; do for p in $PARTS; do
  [[ -s "$A/generated_f01${t}_e${p}.npz" ]] && sets+=("diffusion_f01${t}_e${p}") \
    || log "note: generated_f01${t}_e${p}.npz absent; skipped"
done; done
log "sets: ${sets[*]}"
(( ${#sets[@]} > 4 )) || { log "ABORT: no generated set to score"; exit 1; }

log "=== registering the tags this campaign produced"
$SCANVI_PY - "$REBUILD/panel_2980.py" "$TIERS" "$PARTS" <<'PY'
import re, sys
from pathlib import Path
path, tiers, parts = Path(sys.argv[1]), sys.argv[2].split(), sys.argv[3].split()
src = path.read_text()
tags = tuple(f"f01{t}_e{p}" for t in tiers for p in parts)
line = f"F01_TAGS = {tags!r}\n"
if "F01_TAGS" not in src:
    anchor = "DIFFUSION_TAGS = "
    i = src.index(anchor)
    src = src[:i] + "# 2026-09-23: panels reselected at a 0.1% detection floor; 1x architecture, part 16\n" + line + src[i:]
    src = src.replace(anchor, anchor + "F01_TAGS + ", 1)
    path.write_text(src)
    print("  registered", tags)
else:
    print("  already registered")
PY
rsync -a "$REBUILD/panel_2980.py" "$REBUILD/report_scanvi2980.py" "$REBUILD/report_scanvi2980_extra.py" \
      spark-0110:"$REBUILD/" 2>>"$LOG" || true

log "=== queries on the $N-gene shared panel"
PYTHONNOUSERSITE=1 nice -n 10 "$SCANVI_PY" "$REBUILD/build_benchmark_queries.py" \
  --sets "${sets[@]}" --out-dir "$QUERIES" --analysis-dir "$A" \
  --gene-list-source "$LIST" --expected-n "$N" >> "$LOG" 2>&1 \
  && log "queries built" || { log "ABORT: query build failed"; exit 1; }

log "=== annotation with the shared-panel annotator (CPU)"
PYTHONNOUSERSITE=1 RUN="$ANNOT_RUN" QUERIES="$QUERIES" OUT_ROOT="$LABELS" \
  nice -n 10 bash "$REBUILD/annotate_all_2980.sh" "${sets[@]}" >> "$LOG" 2>&1 \
  && log "annotation done" || { log "ABORT: annotation failed"; exit 1; }

log "=== evaluation (CPU)"
PYTHONNOUSERSITE=1 ANALYSIS="$A" LABELS="$LABELS" OUT="$METRICS" GENE_LIST="$QUERIES/gene_list_2980.json" \
  nice -n 10 bash "$REBUILD/evaluate_all_2980.sh" >> "$LOG" 2>&1 \
  && log "evaluation done" || { log "WARN: evaluation returned non-zero"; }

log "=== results table"
"$CXG_PY" "$PLAN/tools/results_table.py" >> "$LOG" 2>&1 && log "written $PLAN/RESULTS.md" \
  || log "WARN: results table failed"
