#!/usr/bin/env bash
# Top-level orchestrator for the 0.1%-floor panel campaign. Runs unattended for days.
#
# Plan
#   the two GPUs work in parallel. sj_server_2 takes the 15,114-gene panel, which is the long pole
#   (about 33 h to part 16); sj_server_1 takes 2K then 6K (about 11 h + 13 h) and, in the gap
#   between them, trains the shared-panel annotator that every score needs. As each panel reaches
#   part 16 its cells are generated with the drawn read-out and scored on the 1,006 genes all three
#   panels contain.
#
# Safety
#   every GPU step passes a thermal gate (stop at 75 C, resume at 65 C) and the shared GPU lock, so
#   the campaign never runs two CUDA jobs on one card and never pushes a hot card. Training pauses
#   land on a schedule-part checkpoint, so a pause costs minutes, not an epoch. A step that fails
#   without progress is retried; after six attempts its panel is abandoned and the rest continues.
#
# State
#   plans/floor01_campaign_20260923/state/*.json carries each stage's status for a status check.
set -uo pipefail
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
M8=/home/sj_server_1/PBISC/immun-pbmc-fm/model_8_sparse_data_diffusion
PLAN=$M8/plans/floor01_campaign_20260923
REMOTE=spark-0110
PARTS="${PARTS:-16}"
mkdir -p "$PLAN/logs" "$PLAN/state"
LOG=$PLAN/logs/campaign_$(date +%Y%m%dT%H%M%S).log
log() { echo "$(date +%FT%T) [campaign] $*" | tee -a "$LOG"; }
note() { python3 - "$PLAN/state/campaign.json" "$1" <<'PY'
import json, sys, datetime
p, stage = sys.argv[1], sys.argv[2]
try: d = json.load(open(p))
except Exception: d = {"stages": []}
d["stage"] = stage
d["stages"] = (d.get("stages", []) + [stage])[-40:]
d["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
json.dump(d, open(p, "w"), indent=2)
PY
}
rsh() { ssh "$REMOTE" "export XDG_RUNTIME_DIR=/run/user/\$(id -u); export DBUS_SESSION_BUS_ADDRESS=unix:path=\$XDG_RUNTIME_DIR/bus; $*"; }
remote_unit_active() { rsh "systemctl --user is-active --quiet '$1'"; }

log "=== 0.1%-floor campaign: panels 2k / 6k / p15k, 1x architecture, part 16, drawn read-out"
note starting

# ---- sync the plan to sj_server_2 so it can run its own leg ------------------------------------
log "syncing plan and ladder to $REMOTE"
rsh "mkdir -p $PLAN/tools $PLAN/logs $PLAN/state $PLAN/configs $M8/analysis/floor01_benchmark_20260923"
rsync -a "$PLAN/tools/" "$REMOTE:$PLAN/tools/" 2>>"$LOG"
rsync -a "$PLAN/configs/" "$REMOTE:$PLAN/configs/" 2>>"$LOG"
rsync -a "$PLAN/evaluation_manifest_common.json" "$REMOTE:$PLAN/" 2>>"$LOG"
rsync -a "$M8/artifacts/panel_ladder_floor01_1m_20260923/" \
         "$REMOTE:$M8/artifacts/panel_ladder_floor01_1m_20260923/" 2>>"$LOG"
log "sync done"

# ---- sj_server_2: the long pole, started first --------------------------------------------------
note "launch p15k on $REMOTE"
U2=f01-panel-p15k-$(date +%Y%m%d%H%M%S)
rsh "systemd-run --user --quiet --unit=$U2 --working-directory=$M8 \
     --setenv=TIER=p15k /bin/bash $PLAN/tools/train_one_panel.sh" \
  && log "$REMOTE: $U2 training p15k (15,114 genes)" \
  || log "WARN: could not start p15k on $REMOTE"

# ---- sj_server_1: 2k, then the annotator, then 6k ------------------------------------------------
for TIER in 2k 6k; do
  note "train $TIER on sj_server_1"
  log "training $TIER on sj_server_1"
  TIER=$TIER bash "$PLAN/tools/train_one_panel.sh" >> "$LOG" 2>&1
  rc=$?
  log "$TIER training finished (rc=$rc)"
  if [[ "$TIER" == "2k" ]]; then
    note "annotator"
    log "building the shared-panel annotator while 6k has not started"
    bash "$PLAN/tools/build_annotator.sh" >> "$LOG" 2>&1 || log "WARN: annotator stage returned non-zero"
  fi
  note "sample $TIER"
  TIER=$TIER PARTS="$PARTS" bash "$PLAN/tools/score_one_panel.sh" >> "$LOG" 2>&1 \
    || log "WARN: sampling $TIER returned non-zero"
done

# ---- wait for sj_server_2, then sample it --------------------------------------------------------
note "wait for p15k"
log "waiting for p15k on $REMOTE"
while remote_unit_active "$U2.service"; do sleep 300; done
log "p15k training unit ended"
note "sample p15k"
rsh "TIER=p15k PARTS='$PARTS' /bin/bash $PLAN/tools/score_one_panel.sh" >> "$LOG" 2>&1 \
  || log "WARN: sampling p15k returned non-zero"
log "pulling p15k cells to sj_server_1"
rsync -a "$REMOTE:$M8/analysis/floor01_benchmark_20260923/" \
         "$M8/analysis/floor01_benchmark_20260923/" 2>>"$LOG"

# ---- score every panel on the shared genes --------------------------------------------------------
note "benchmark"
log "scoring all panels on the shared gene set"
bash "$PLAN/tools/benchmark_all.sh" >> "$LOG" 2>&1 || log "WARN: benchmark returned non-zero"

note done
log "=== campaign finished; see $PLAN/state/ and $PLAN/RESULTS.md"
