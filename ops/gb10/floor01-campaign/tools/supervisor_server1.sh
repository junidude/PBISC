#!/usr/bin/env bash
# Supervisor on sj_server_1: watches the GPU queue on sj_server_2, collects its output, and runs the
# CPU half of the campaign here.
#
# The two cards run different panels, so this supervisor waits for both legs, pulls whatever each
# has produced, and runs the CPU half here: queries, annotation and evaluation. It refreshes the
# results table on every pass, so the table is readable at any moment rather than only at the end.
#
#   env: POLL_S (600), MAX_H (110)
set -uo pipefail
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
M8=/home/sj_server_1/PBISC/immun-pbmc-fm/model_8_sparse_data_diffusion
PLAN=$M8/plans/floor01_campaign_20260923
A=$M8/analysis/floor01_benchmark_20260923
REMOTE=spark-0110
POLL_S="${POLL_S:-600}"; MAX_H="${MAX_H:-110}"
# the panels to collect are whatever the campaign has configs for, so a panel added in a later round
# is pulled without editing this file
TIERS="${TIERS:-$(python3 -c "import json;print(' '.join(json.load(open('$PLAN/configs/INDEX.json'))))" 2>/dev/null)}"
TIERS="${TIERS:-2k 6k p15k}"
CXG_PY=/home/sj_server_1/miniforge3/envs/cxg_corpus/bin/python
mkdir -p "$PLAN/logs" "$PLAN/state" "$A"
LOG=$PLAN/logs/supervisor_$(date +%Y%m%dT%H%M%S).log
log() { echo "$(date +%FT%T) [super] $*" | tee -a "$LOG"; }
rsh() { ssh "$REMOTE" "export XDG_RUNTIME_DIR=/run/user/\$(id -u); export DBUS_SESSION_BUS_ADDRESS=unix:path=\$XDG_RUNTIME_DIR/bus; $*"; }
start=$(date +%s)

log "=== supervising the GPU queue on $REMOTE; CPU scoring runs here"
while :; do
  (( $(date +%s) - start > MAX_H * 3600 )) && { log "ABORT: ${MAX_H} h budget reached"; break; }

  # collect whatever exists so far (cells, logs, run histories, state)
  rsync -a --ignore-existing "$REMOTE:$A/" "$A/" 2>>"$LOG"
  rsync -a "$REMOTE:$PLAN/state/" "$PLAN/state/" 2>>"$LOG"
  rsync -a "$REMOTE:$PLAN/logs/" "$PLAN/logs/remote/" 2>>"$LOG"
  for t in $TIERS; do
    rsync -a "$REMOTE:$M8/runs/f01_${t}_1x_seed20260627/history.json" \
             "$M8/runs/f01_${t}_1x_seed20260627/" 2>/dev/null
  done
  "$CXG_PY" "$PLAN/tools/results_table.py" > /dev/null 2>&1

  remote_busy=0; local_busy=0
  rsh "systemctl --user is-active --quiet 'f01-gpuqueue-*'" && remote_busy=1
  systemctl --user is-active --quiet 'f01-gpuqueue-*' && local_busy=1
  if (( remote_busy || local_busy )); then
    stages=$(for f in "$PLAN"/state/gpu_queue_*.json; do
               [[ -f "$f" ]] && "$CXG_PY" -c "import json,sys;d=json.load(open('$f'));print('$(basename "$f" .json | sed s/gpu_queue_//)='+str(d.get('stage','?')))" 2>/dev/null
             done | tr '\n' ' ')
    log "running [$stages]; $(ls "$A"/generated_f01*.npz 2>/dev/null | wc -l) cell sets collected"
    sleep "$POLL_S"; continue
  fi
  log "both GPU legs have finished"
  break
done

log "=== final collection"
rsync -a "$REMOTE:$A/" "$A/" 2>>"$LOG"
rsync -a "$REMOTE:$PLAN/state/" "$PLAN/state/" 2>>"$LOG"
for t in $TIERS; do
  rsync -a "$REMOTE:$M8/runs/f01_${t}_1x_seed20260627/history.json" \
           "$M8/runs/f01_${t}_1x_seed20260627/" 2>/dev/null
done
# the annotator is built on whichever host got there first; never clobber a local copy
rsync -a --ignore-existing "$REMOTE:$M8/plans/aifi_scanvi_rebuild_20260916/runs/aifi_scanvi_f01common_v1/" \
         "$M8/plans/aifi_scanvi_rebuild_20260916/runs/aifi_scanvi_f01common_v1/" 2>>"$LOG"
rsync -a --ignore-existing "$REMOTE:$M8/plans/aifi_scanvi_rebuild_20260916/reference/" \
         "$M8/plans/aifi_scanvi_rebuild_20260916/reference/" 2>>"$LOG"
log "collected $(ls "$A"/generated_f01*.npz 2>/dev/null | wc -l) cell sets"

log "=== CPU scoring on sj_server_1"
TIERS="$TIERS" bash "$PLAN/tools/benchmark_all.sh" >> "$LOG" 2>&1 || log "WARN: benchmark returned non-zero"
"$CXG_PY" "$PLAN/tools/results_table.py" >> "$LOG" 2>&1
log "=== campaign finished; read $PLAN/RESULTS.md"
