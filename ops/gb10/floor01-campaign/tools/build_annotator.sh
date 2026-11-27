#!/usr/bin/env bash
# Build the scANVI annotator for the shared scoring panel of the 0.1%-floor ladder.
#
# The three panels are nested (2K within 6K within 15,114), so the only gene set all three can be
# scored on is the benchmark panel intersected with the smallest of them: 1,006 genes. Padding the
# rest of the 2,980-gene benchmark panel with zeros would record absences where the 2K model has no
# output coordinate at all, so the comparison uses the intersection instead.
#
# The annotator is trained from the AIFI atlas alone and depends on no checkpoint, so it can run in
# any GPU gap. It is a prerequisite for every score, which is why the campaign builds it before the
# first panel finishes training rather than after.
#
#   env: MAX_WAIT_H (24)
set -uo pipefail
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
M8=/home/sj_server_1/PBISC/immun-pbmc-fm/model_8_sparse_data_diffusion
PLAN=$M8/plans/floor01_campaign_20260923
REBUILD=$M8/plans/aifi_scanvi_rebuild_20260916
SCANVI_PY=/home/sj_server_1/miniforge3/envs/scanvi/bin/python
LIST=$PLAN/evaluation_manifest_common.json
CFG=$REBUILD/config_f01common.json
REF=$($SCANVI_PY -c "import json;print(json.load(open('$CFG'))['reference_h5ad'])")
OUT=$($SCANVI_PY -c "import json;print(json.load(open('$CFG'))['output_dir'])")
N=$($SCANVI_PY -c "import json;print(len(json.load(open('$LIST'))['evaluation_gene_ids']))")
MAX_WAIT_H="${MAX_WAIT_H:-24}"
mkdir -p "$PLAN/logs" "$PLAN/queries"
LOG=$PLAN/logs/annotator_$(date +%Y%m%dT%H%M%S).log
log() { echo "$(date +%FT%T) [annot] $*" | tee -a "$LOG"; }
start=$(date +%s)
unit_running() {  # the scANVI unit is started with RemainAfterExit=yes and stays "active (exited)"
                  # after it ends, so is-active would hold this wait open forever; watch SubState
  local u
  for u in $(systemctl --user list-units --all --plain --no-legend "$1" 2>/dev/null | awk '{print $1}'); do
    [[ "$(systemctl --user show "$u" -p SubState --value)" == "running" ]] && return 0
  done
  return 1
}
complete() { "$SCANVI_PY" -c "import json,sys;sys.exit(0 if json.load(open('$OUT/status.json'))['state']=='complete' else 1)" 2>/dev/null; }

if complete; then log "annotator already complete at $OUT"; exit 0; fi

log "=== reference on the $N-gene shared panel (CPU)"
if [[ -s "$REF" ]]; then
  log "reference already built"
else
  PYTHONNOUSERSITE=1 "$SCANVI_PY" "$REBUILD/build_reference_2980.py" \
    --gene-list-source "$LIST" --expected-n "$N" \
    --gene-list-json "$PLAN/queries/gene_list_common.json" \
    --gene-list-txt "$PLAN/queries/gene_list_common.txt" \
    --name "$(basename "$REF")" --manifest-key f01_common >> "$LOG" 2>&1 \
    && log "reference built" || { log "ABORT: reference build failed"; exit 1; }
fi

log "=== annotator (GPU); waits for a thermal and lock gap"
while ! complete; do
  if (( $(date +%s) - start > MAX_WAIT_H * 3600 )); then log "ABORT: no GPU gap in ${MAX_WAIT_H} h"; exit 1; fi
  if verdict=$(bash "$PLAN/tools/thermal_guard.sh") \
     && bash "$M8/plans/arch_ablation_6k_20260913/tools/gpu_usable.sh" >/dev/null 2>&1; then
    log "gate open ($verdict); launching"
    if bash "$REBUILD/launch_train.sh" f01common >> "$LOG" 2>&1; then
      until complete || ! unit_running 'pbisc-aifi-scanvi-f01common-*'; do sleep 60; done
      complete && { log "annotator complete"; break; }
      log "launch ended without completing; retrying after a pause"
    else
      log "launch refused (GPU busy or seal mismatch); retrying"
    fi
  fi
  sleep 120
done

log "=== held-out accuracy (compare with the 2,980-gene annotator: L2 macro-F1 0.870, L1 0.973)"
"$SCANVI_PY" - "$OUT" <<'PYEOF' 2>&1 | tee -a "$LOG"
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
for path in sorted(root.glob("*.json")):
    try: payload = json.loads(path.read_text())
    except Exception: continue
    def walk(obj, prefix=""):
        if isinstance(obj, dict):
            for k, v in obj.items(): walk(v, f"{prefix}.{k}" if prefix else k)
        elif isinstance(obj, (int, float)) and any(s in prefix.lower() for s in ("acc", "f1", "macro", "balanced")):
            print(f"  {path.name}:{prefix} = {obj:.4f}")
    walk(payload)
PYEOF
log "annotator ready at $OUT"
