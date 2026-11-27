#!/usr/bin/env bash
# All GPU work of the campaign, run serially on sj_server_2. Started on that host.
#
# sj_server_1's card is held by someone else's vLLM endpoint, which must not be disturbed, so the
# two GB10s cannot be used in parallel for this campaign. sj_server_2 is free and has room for the
# three runs, so it takes every GPU stage in order: the largest panel first (already running when
# this queue starts, and skipped if so), then the two smaller ones, then the shared-panel
# annotator, then generation for all three. Serial on one card is about 60 h, inside the four days.
#
# Each stage has its own thermal gate and its own restart budget, so one failure does not take the
# queue down: the stage is abandoned and the next one starts.
#
#   env: TIERS ("p15k 2k 6k"), PARTS ("16"), DO_ANNOTATOR (1)
#
# With both cards available the tiers are split across hosts and only one host builds the
# shared-panel annotator, so the two legs never contend for the same GPU or write the same run.
set -uo pipefail
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
M8=/home/sj_server_1/PBISC/immun-pbmc-fm/model_8_sparse_data_diffusion
PLAN=$M8/plans/floor01_campaign_20260923
TIERS="${TIERS:-p15k 2k 6k}"; PARTS="${PARTS:-16}"; DO_ANNOTATOR="${DO_ANNOTATOR:-1}"
mkdir -p "$PLAN/logs" "$PLAN/state"
LOG=$PLAN/logs/gpu_queue_$(hostname -s)_$(date +%Y%m%dT%H%M%S).log
STATE_FILE=$PLAN/state/gpu_queue_$(hostname -s).json
log() { echo "$(date +%FT%T) [queue] $*" | tee -a "$LOG"; }
note() { python3 - "$STATE_FILE" "$1" <<'PY'
import json, sys, datetime
p, stage = sys.argv[1], sys.argv[2]
try: d = json.load(open(p))
except Exception: d = {"history": []}
d["stage"] = stage
d["history"] = (d.get("history", []) + [f"{datetime.datetime.now().isoformat(timespec='seconds')} {stage}"])[-60:]
json.dump(d, open(p, "w"), indent=2)
PY
}
parts_done() { python3 - "$M8/runs/f01_${1}_1x_seed20260627/history.json" <<'PY' 2>/dev/null || echo 0
import json, sys
try: print(max((int(e["epoch"]) for e in json.load(open(sys.argv[1]))["epochs"]), default=0))
except Exception: print(0)
PY
}

unit_running() {  # true only while a matching unit still has a live process. A trainer unit is
                  # started with RemainAfterExit=yes and stays "active (exited)" once it finishes,
                  # so is-active never falls; match on SubState, as train_one_panel.sh does.
  local u
  for u in $(systemctl --user list-units --all --plain --no-legend "$1" 2>/dev/null | awk '{print $1}'); do
    [[ "$(systemctl --user show "$u" -p SubState --value)" == "running" ]] && return 0
  done
  return 1
}
training_live() {  # the trainer itself, or the panel wrapper that relaunches it after a thermal pause
  unit_running "f01-train-${1}-*" || unit_running "f01-panel-${1}-*"
}

log "=== GPU queue on $(hostname -s): tiers '$TIERS', target part 16, drawn read-out"

for TIER in $TIERS; do
  # a tier already being trained by an earlier launch is left alone and waited for
  if training_live "$TIER"; then
    log "$TIER already training; waiting for it"
    note "wait $TIER"
    while training_live "$TIER"; do sleep 300; done
    log "$TIER training ended at part $(parts_done "$TIER")"
  fi
  if (( $(parts_done "$TIER") >= 16 )); then
    log "$TIER already at part 16; skipping training"
  else
    note "train $TIER"
    log "--- training $TIER"
    TIER=$TIER bash "$PLAN/tools/train_one_panel.sh" >> "$LOG" 2>&1
    log "$TIER training returned $? at part $(parts_done "$TIER")"
  fi
done

if [[ "$DO_ANNOTATOR" == "1" ]]; then
  note annotator
  log "--- shared-panel annotator"
  bash "$PLAN/tools/build_annotator.sh" >> "$LOG" 2>&1 || log "WARN: annotator stage returned non-zero"
else
  log "--- annotator is the other host's job; skipping"
fi

for TIER in $TIERS; do
  note "sample $TIER"
  log "--- sampling $TIER"
  TIER=$TIER PARTS="$PARTS" bash "$PLAN/tools/score_one_panel.sh" >> "$LOG" 2>&1 \
    || log "WARN: sampling $TIER returned non-zero"
done

note done
log "=== GPU queue finished; sj_server_1 collects and scores"
