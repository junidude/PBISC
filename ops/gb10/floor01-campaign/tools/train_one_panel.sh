#!/usr/bin/env bash
# Train one panel to part 16 on the host it is started on, pausing whenever the GPU is too hot.
#
# The trainer checkpoints at every schedule part, so a thermal pause is a stop-and-resume rather
# than lost work: the loop stops the unit, waits for the card to fall back under the resume mark,
# and starts again from checkpoint_latest.pt. The same path handles an unexpected crash, up to
# MAX_RESTARTS times; after that the panel is abandoned and the campaign moves on, which is the
# failure policy the user chose for an unattended run.
#
#   env: TIER (2k|6k|p15k), MAX_RESTARTS (6), POLL_S (120)
set -uo pipefail
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
ROOT=/home/sj_server_1/PBISC/immun-pbmc-fm/model_8_sparse_data_diffusion
PLAN=$ROOT/plans/floor01_campaign_20260923
TIER="${TIER:?TIER}"; MAX_RESTARTS="${MAX_RESTARTS:-6}"; POLL_S="${POLL_S:-120}"
CONFIG=$PLAN/configs/${TIER}_1x.json
RUN=$ROOT/runs/f01_${TIER}_1x_seed20260627
LOG=$PLAN/logs/train_${TIER}_$(hostname -s).log
STATE=$PLAN/state/train_${TIER}.json
mkdir -p "$PLAN/logs" "$PLAN/state"
log() { echo "$(date +%FT%T) [$TIER] $*" | tee -a "$LOG"; }

for cand in /home/sj_server_2/miniforge3/envs/b2sc-infer/bin/python \
            /home/sj_server_1/miniforge3/envs/b2sc-cu130/bin/python; do
  [[ -x "$cand" ]] && { PY=$cand; break; }
done
CFG_SHA=$(sha256sum "$CONFIG" | cut -d' ' -f1)

epochs_done() { python3 - "$RUN/history.json" <<'PY' 2>/dev/null || echo 0
import json, sys
try: print(max((int(e["epoch"]) for e in json.load(open(sys.argv[1]))["epochs"]), default=0))
except Exception: print(0)
PY
}
write_state() {
  python3 - "$STATE" "$TIER" "$1" "$2" "$3" <<'PY'
import json, sys, datetime
json.dump({"tier": sys.argv[2], "status": sys.argv[3], "epochs_done": int(sys.argv[4]),
           "restarts": int(sys.argv[5]), "host": __import__("socket").gethostname(),
           "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()},
          open(sys.argv[1], "w"), indent=2)
PY
}

restarts=0
log "start: config $(basename "$CONFIG") sha ${CFG_SHA:0:12}, run $(basename "$RUN"), target part 16"
while :; do
  done_n=$(epochs_done)
  write_state running "$done_n" "$restarts"
  if (( done_n >= 16 )); then log "part 16 reached; training complete"; write_state complete "$done_n" "$restarts"; exit 0; fi

  # thermal and lock gate
  until verdict=$(bash "$PLAN/tools/thermal_guard.sh") && bash "$ROOT/plans/arch_ablation_6k_20260913/tools/gpu_usable.sh" >/dev/null; do
    log "waiting: ${verdict:-thermal} / $(bash "$ROOT/plans/arch_ablation_6k_20260913/tools/gpu_usable.sh" 2>&1 | tail -1)"
    write_state waiting "$done_n" "$restarts"
    sleep "$POLL_S"
  done
  log "gate open ($verdict); resuming from part $done_n"

  UNIT=f01-train-${TIER}-$(date +%Y%m%d%H%M%S)
  RESUME_ARG=()
  [[ -s "$RUN/checkpoint_latest.pt" ]] && RESUME_ARG=(--resume "$RUN/checkpoint_latest.pt")
  # the trainer refuses to run outside ml.slice; these are the limits the verified launcher uses
  systemd-run --user --quiet --unit="$UNIT" --slice=ml.slice --expand-environment=no \
    --service-type=exec --working-directory="$ROOT" \
    -p MemoryHigh=40G -p MemoryMax=48G -p MemorySwapMax=0 -p TasksMax=512 \
    -p OOMPolicy=kill -p OOMScoreAdjust=500 -p Restart=no \
    -p KillMode=control-group -p RemainAfterExit=yes \
    -p StandardOutput=append:"$PLAN/logs/trainer_${TIER}_$(hostname -s).log" \
    -p StandardError=inherit -p StandardInput=null \
    /usr/bin/flock --exclusive --nonblock "$XDG_RUNTIME_DIR/ml-gpu0.lock" \
    /usr/bin/env CUDA_VISIBLE_DEVICES=0 PBISC_ALLCELL_MANAGED=1 PYTHONDONTWRITEBYTECODE=1 \
    PBISC_SDD_FAST_ROWS=4 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u "$ROOT/scripts/train_allcell_sdd.py" --config "$CONFIG" \
    --expected-config-sha256 "$CFG_SHA" "${RESUME_ARG[@]}" \
    || { log "could not start unit $UNIT"; sleep "$POLL_S"; continue; }
  log "unit $UNIT started"

  # supervise: stop the trainer ourselves if the card gets hot, so the pause lands on a checkpoint
  # RemainAfterExit keeps the unit "active" after the process ends, so watch SubState
  while [[ "$(systemctl --user show "$UNIT.service" -p SubState --value)" == "running" ]]; do
    if ! verdict=$(bash "$PLAN/tools/thermal_guard.sh"); then
      log "THERMAL: $verdict -> stopping $UNIT to cool down"
      systemctl --user stop "$UNIT.service"
      break
    fi
    sleep "$POLL_S"
  done

  result=$(systemctl --user show "$UNIT.service" -p Result --value 2>/dev/null)
  after=$(epochs_done)
  log "unit $UNIT ended (Result=$result) at part $after"
  systemctl --user reset-failed "$UNIT.service" 2>/dev/null

  if (( after >= 16 )); then log "part 16 reached"; write_state complete "$after" "$restarts"; exit 0; fi
  if (( after > done_n )); then
    log "progress made ($done_n -> $after); continuing"
  else
    restarts=$((restarts + 1))
    log "no progress; restart $restarts of $MAX_RESTARTS"
    if (( restarts >= MAX_RESTARTS )); then
      log "ABANDON: $MAX_RESTARTS restarts without progress; leaving checkpoints in place"
      write_state abandoned "$after" "$restarts"; exit 1
    fi
    sleep "$POLL_S"
  fi
done
