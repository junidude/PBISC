#!/usr/bin/env bash
# Fills the gap the user pointed out: the condition-swap controls and the proportion-hint arm were
# only ever read out at a threshold, so they cannot be compared with the arms that are now read out
# by drawing. Nothing is refitted -- same checkpoints, same conditions, same seed, same 50
# deterministic steps; only the rule that turns support logits into a sparsity pattern changes.
#
#   condflipbern / condpermbern / condmeanbern   bundle_v2 part 16, the three condition swaps
#   propbern_e16_pred / propbern_e16_oracle      prop_v1 part 16, both proportion hints
#
# Scheduling
#   this is strictly second in line behind the 0.1%-floor campaign. Phase A waits until this host's
#   campaign queue reports done before touching the GPU, and phase B waits until sj_server_2's queue
#   is done too, because the scoring pipeline lives on that host and a CPU pipeline next to a running
#   trainer there has cost a run 5x before. Both phases are idempotent: a set whose receipt already
#   matches its NPZ is skipped.
#
#   env: MAX_WAIT_H (60), POLL_S (300)
set -uo pipefail
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
M8=/home/sj_server_1/PBISC/immun-pbmc-fm/model_8_sparse_data_diffusion
PLAN=$M8/plans/floor01_campaign_20260923
A=$M8/analysis/scsemi_benchmark_diffusion_20260913
PROP=$M8/plans/prop_condition_6k_20260916
REBUILD=$M8/plans/aifi_scanvi_rebuild_20260916
REMOTE=spark-0110
COND=$M8/artifacts/gse135779_scsemi_split_target42_20260913/donor_conditions.npz
BUNDLE_CKPT=$M8/plans/threshold_rescore_20260922/ckpt_tmp/s0_6k_allK_topup16_seed20260627_bundle_v2__e016.pt
PROP_REMOTE=$M8/runs/s0_6k_allK_topup16_seed20260627_prop_v1/checkpoint_epoch_016.pt
PROP_LOCAL=$PLAN/ckpt_tmp/s0_6k_allK_topup16_seed20260627_prop_v1__e016.pt
MAX_WAIT_H="${MAX_WAIT_H:-60}"; POLL_S="${POLL_S:-300}"
PY=/home/sj_server_1/miniforge3/envs/b2sc/bin/python
mkdir -p "$PLAN/logs" "$PLAN/state" "$PLAN/ckpt_tmp"
LOG=$PLAN/logs/legacy_bern_$(date +%Y%m%dT%H%M%S).log
log() { echo "$(date +%FT%T) [legacy] $*" | tee -a "$LOG"; }
note() { python3 - "$PLAN/state/legacy_bern.json" "$1" <<'PY'
import json, sys, datetime
p, stage = sys.argv[1], sys.argv[2]
try: d = json.load(open(p))
except Exception: d = {"history": []}
d["stage"] = stage
d["history"] = (d.get("history", []) + [f"{datetime.datetime.now().isoformat(timespec='seconds')} {stage}"])[-60:]
json.dump(d, open(p, "w"), indent=2)
PY
}
start=$(date +%s)
budget_left() { (( $(date +%s) - start < MAX_WAIT_H * 3600 )); }
queue_done() {  # no argument = this host's queue; "remote" = read sj_server_2's own copy over ssh
  local f=$PLAN/state/gpu_queue_$(hostname -s).json stage
  if [[ "${1:-}" == "remote" ]]; then
    stage=$(ssh "$REMOTE" "python3 -c \"import json;print(json.load(open('$PLAN/state/gpu_queue_spark-0110.json')).get('stage',''))\"" 2>/dev/null)
  else
    stage=$(python3 -c "import json;print(json.load(open('$f')).get('stage',''))" 2>/dev/null)
  fi
  [[ "$stage" == "done" ]]
}
receipt_ok() {  # $1 = set id; true when the NPZ matches the sha in its receipt
  python3 - "$A/generated_$1.log" "$A/generated_$1.npz" <<'PY' 2>/dev/null
import hashlib, json, sys
try:
    want = json.load(open(sys.argv[1])).get("output_sha256")
    h = hashlib.sha256()
    with open(sys.argv[2], "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    sys.exit(0 if want and want == h.hexdigest() else 1)
except Exception:
    sys.exit(1)
PY
}

log "=== drawn read-out for the condition swaps and the proportion arm"
note "wait for the campaign on $(hostname -s)"

# ---- phase A gate: this host's campaign GPU work must be finished ---------------------------------
log "waiting for this host's campaign queue to finish"
until queue_done && ! systemctl --user is-active --quiet 'f01-gpuqueue-*'; do
  budget_left || { log "ABORT: ${MAX_WAIT_H} h budget reached while waiting for the campaign"; note aborted; exit 1; }
  sleep "$POLL_S"
done
log "campaign GPU work on this host is done"

# ---- phase A1: the three condition swaps, drawn -------------------------------------------------
note "sample condition swaps"
if [[ -s "$BUNDLE_CKPT" ]]; then
  until verdict=$(bash "$PLAN/tools/thermal_guard.sh"); do
    log "waiting on temperature: $verdict"; sleep 120
  done
  log "--- condflipbern / condpermbern / condmeanbern ($verdict)"
  CKPT="$BUNDLE_CKPT" EPOCH=16 VARIANTS="condflip condperm condmean" READOUT=bernoulli TAG_SUFFIX=bern \
    bash "$M8/plans/conditioning_use_20260921/tools/sample_variants_server2.sh" >> "$LOG" 2>&1 \
    && log "condition swaps sampled" || log "WARN: condition-swap sampling returned non-zero"
else
  log "WARN: bundle_v2 part-16 checkpoint absent at $BUNDLE_CKPT; condition swaps skipped"
fi

# ---- phase A2: the proportion arm, drawn ----------------------------------------------------------
# the diffusion checkpoints live on sj_server_2 by standing decision, so this one is copied over for
# the sampling run, verified by sha256 against the source, and deleted again afterwards.
note "sample proportion arm"
if receipt_ok propbern_e16_pred && receipt_ok propbern_e16_oracle; then
  log "proportion arm already sampled; skipped"
else
  log "--- pulling the prop part-16 checkpoint from $REMOTE"
  want=$(ssh "$REMOTE" "sha256sum '$PROP_REMOTE'" 2>>"$LOG" | cut -d' ' -f1)
  ionice -c3 rsync -a --bwlimit=150000 "$REMOTE:$PROP_REMOTE" "$PROP_LOCAL" >> "$LOG" 2>&1
  got=$(sha256sum "$PROP_LOCAL" 2>/dev/null | cut -d' ' -f1)
  if [[ -z "$want" || "$want" != "$got" ]]; then
    log "WARN: prop checkpoint sha mismatch (want ${want:0:12} got ${got:0:12}); proportion arm skipped"
    rm -f "$PROP_LOCAL"
  else
    log "prop checkpoint verified ${got:0:12}"
    for hint in pred oracle; do
      case $hint in
        pred)   csv=$PROP/predictor_v1/benchmark_hint_predicted.csv ;;
        oracle) csv=$PROP/predictor_v1/benchmark_hint_oracle.csv ;;
      esac
      set_id=propbern_e16_$hint
      receipt_ok "$set_id" && { log "$set_id already sampled; skipped"; continue; }
      until verdict=$(bash "$PLAN/tools/thermal_guard.sh"); do
        log "waiting on temperature: $verdict"; sleep 120
      done
      log "--- $set_id ($verdict)"
      "$HOME/.local/bin/ml-run" /usr/bin/env CUDA_VISIBLE_DEVICES=0 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$M8/src" OMP_NUM_THREADS=4 \
        "$PY" -u "$M8/scripts/sample_sdd_standalone.py" \
        --checkpoint "$PROP_LOCAL" --condition-npz "$COND" --output "$A/generated_${set_id}.npz" \
        --weights ema --batch-size 256 --steps 50 --seed 20260913 --device cuda \
        --conditioner-source embedded --proportion-csv "$csv" --support-readout bernoulli \
        > "$A/generated_${set_id}.log" 2> "$A/generated_${set_id}.err" \
        && log "$set_id sampled" || log "WARN: $set_id sampling failed (see generated_${set_id}.err)"
    done
    rm -f "$PROP_LOCAL" && log "local prop checkpoint copy deleted (it stays on $REMOTE)"
  fi
fi

# ---- phase B gate: the scoring tree lives on sj_server_2, which must be free ----------------------
note "wait for $REMOTE"
log "waiting for the campaign queue on $REMOTE to finish"
until queue_done remote && ! ssh "$REMOTE" \
      "export XDG_RUNTIME_DIR=/run/user/\$(id -u); systemctl --user is-active --quiet 'f01-gpuqueue-*'"; do
  budget_left || { log "ABORT: ${MAX_WAIT_H} h budget reached while waiting for $REMOTE"; note aborted; exit 1; }
  sleep "$POLL_S"
done
log "$REMOTE is free"

# ---- phase B: register the new tags and score ------------------------------------------------------
note "benchmark"
log "=== registering propbern tags"
"$PY" - "$REBUILD/panel_2980.py" <<'PY' >> "$LOG" 2>&1
import sys
from pathlib import Path
path = Path(sys.argv[1]); src = path.read_text()
line = 'PROPBERN_TAGS = ("propbern_e16_pred", "propbern_e16_oracle")\n'
if "PROPBERN_TAGS" not in src:
    anchor = "DIFFUSION_TAGS = "
    i = src.index(anchor)
    src = src[:i] + "# 2026-09-23: the proportion-hint arm read out by drawing rather than at a threshold\n" + line + src[i:]
    src = src.replace(anchor, anchor + "PROPBERN_TAGS + ", 1)
    path.write_text(src)
    print("  registered PROPBERN_TAGS")
else:
    print("  PROPBERN_TAGS already registered")
PY
rsync -a "$REBUILD/panel_2980.py" "$REMOTE:$REBUILD/" >> "$LOG" 2>&1 || log "WARN: could not sync panel_2980.py"

push_and_verify() {  # $1 = set id
  ssh "$REMOTE" "test -s $A/generated_$1.npz" 2>/dev/null && { log "$1 already on $REMOTE"; return 0; }
  [[ -s "$A/generated_$1.npz" && -s "$A/generated_$1.log" ]] || { log "WARN: $1 was never produced; not scored"; return 1; }
  log "pushing $1 to $REMOTE"
  ionice -c3 rsync -a --bwlimit=150000 "$A/generated_$1.npz" "$A/generated_$1.log" "$REMOTE:$A/" >> "$LOG" 2>&1
  local want got
  want=$(python3 -c "import json;print(json.load(open('$A/generated_$1.log')).get('output_sha256',''))" 2>/dev/null)
  got=$(ssh "$REMOTE" "sha256sum $A/generated_$1.npz 2>/dev/null" | cut -d' ' -f1)
  [[ -n "$want" && "$want" == "$got" ]] && { log "$1 verified ${got:0:12}"; return 0; }
  log "WARN: $1 sha mismatch after push; not scored"; return 1
}

declare -a JOBS=()
for v in condflipbern condpermbern condmeanbern; do
  push_and_verify "${v}_e16" && JOBS+=("$v:16")
done
ok_pred=0; ok_oracle=0
push_and_verify propbern_e16_pred   && ok_pred=1
push_and_verify propbern_e16_oracle && ok_oracle=1

for job in "${JOBS[@]}"; do
  tag=${job%%:*}; epochs=${job#*:}; epochs=${epochs//,/ }
  log "--- benchmark $tag (epochs $epochs)"
  WAIT_MARKER=0 TAG="$tag" EPOCHS="$epochs" SAMPLE_HOST=server2 MAX_WAIT_H=12 \
    bash "$M8/plans/arch_ablation_6k_20260913/tools/bench_tag_on_server2.sh" >> "$LOG" 2>&1 \
    && log "benchmark $tag done" || log "WARN: benchmark $tag failed; continuing"
done

# The proportion arm is a pred/oracle pair, not a TAG_eN series. bench_tag_on_server2.sh drives
# pipeline_diffusion_epochs.sh, which rejects such a name outright ("bad epoch '16_pred'"), so this
# pair goes through pipeline_prop.sh, the pipeline written for that shape; TAG_PREFIX points it at
# the drawn read-out. It writes into this host's benchmark tree, so it runs here, and waits for a
# trainer-free gap first for the same reason phase B waits for sj_server_2.
if (( ok_pred && ok_oracle )); then
  log "--- benchmark propbern (pred + oracle, epoch 16)"
  until [[ -z "$(systemctl --user list-units --no-legend --state=running 'f01-train-*' 'pbisc-*train*')" ]] \
        && (( $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) >= 40 )); do
    budget_left || { log "ABORT: no trainer-free CPU gap for propbern within the budget"; note aborted; exit 1; }
    log "waiting for a trainer-free CPU gap on $(hostname -s)"; sleep "$POLL_S"
  done
  BU=propbern-bench-$(date +%Y%m%d%H%M%S)
  if systemd-run --user --quiet --unit="$BU" -p MemoryMax=64G -p MemorySwapMax=0 -p Restart=no \
       --working-directory="$M8" --setenv=PYTHONNOUSERSITE=1 --setenv=CUDA_VISIBLE_DEVICES= \
       --setenv=TAG_PREFIX=propbern \
       -p StandardOutput=append:"$PLAN/logs/propbern_bench_$(date +%Y%m%dT%H%M%S).log" \
       -p StandardError=inherit \
       /usr/bin/nice -n 10 /bin/bash "$A/pipeline_prop.sh" 16; then
    log "$BU started"
    while [[ "$(systemctl --user show "$BU" -p SubState --value)" == "running" ]]; do sleep 60; done
    [[ -s "$A/DONE_propbern_e16" ]] && log "benchmark propbern done" \
      || log "WARN: benchmark propbern failed (see $A/FAILED_propbern_e16)"
  else
    log "WARN: could not start $BU; proportion arm not scored"
  fi
else
  log "WARN: propbern pair incomplete (pred=$ok_pred oracle=$ok_oracle); proportion arm not scored"
fi

note done
log "=== drawn read-out follow-on finished; scores are in $A/metrics_scanvi2980/"
