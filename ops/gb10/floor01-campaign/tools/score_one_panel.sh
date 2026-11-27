#!/usr/bin/env bash
# Generate the 42-donor SLE benchmark cells from one trained panel and score them.
#
# Sampling uses the drawn read-out, which is the campaign's conclusion about how the support head
# should be turned into a sparsity pattern: each gene is drawn from its own predicted detection
# probability, so there is no threshold to set. Scoring restricts every panel to the same 1,006
# genes, the only set all three panels contain.
#
#   env: TIER (2k|6k|p15k), PARTS ("16" or "14 15 16"), MAX_WAIT_H (24)
set -uo pipefail
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
M8=/home/sj_server_1/PBISC/immun-pbmc-fm/model_8_sparse_data_diffusion
PLAN=$M8/plans/floor01_campaign_20260923
A=$M8/analysis/floor01_benchmark_20260923
TIER="${TIER:?TIER}"; PARTS="${PARTS:-16}"; MAX_WAIT_H="${MAX_WAIT_H:-24}"
RUN=$M8/runs/f01_${TIER}_1x_seed20260627
COND=$M8/artifacts/gse135779_scsemi_split_target42_20260913/donor_conditions.npz
SEED=20260913
mkdir -p "$PLAN/logs" "$A"
LOG=$PLAN/logs/score_${TIER}_$(hostname -s).log
log() { echo "$(date +%FT%T) [$TIER score] $*" | tee -a "$LOG"; }
for cand in /home/sj_server_2/miniforge3/envs/b2sc-infer/bin/python \
            /home/sj_server_1/miniforge3/envs/b2sc-cu130/bin/python; do
  [[ -x "$cand" ]] && { PY=$cand; break; }
done
start=$(date +%s)

for part in $PARTS; do
  CKPT=$RUN/checkpoint_epoch_$(printf '%03d' "$part").pt
  OUTNPZ=$A/generated_f01${TIER}_e${part}.npz
  REC=$A/generated_f01${TIER}_e${part}.log
  if [[ -s "$OUTNPZ" && -s "$REC" ]]; then log "part $part already sampled"; continue; fi
  until [[ -s "$CKPT" ]]; do
    (( $(date +%s) - start > MAX_WAIT_H * 3600 )) && { log "ABORT: $CKPT never appeared"; exit 1; }
    log "waiting for $(basename "$CKPT")"; sleep 300
  done
  until verdict=$(bash "$PLAN/tools/thermal_guard.sh") \
        && bash "$M8/plans/arch_ablation_6k_20260913/tools/gpu_usable.sh" >/dev/null 2>&1; do
    (( $(date +%s) - start > MAX_WAIT_H * 3600 )) && { log "ABORT: no GPU gap"; exit 1; }
    sleep 120
  done
  log "sampling part $part with the drawn read-out ($verdict)"
  "$HOME/.local/bin/ml-run" /usr/bin/env CUDA_VISIBLE_DEVICES=0 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$M8/src" OMP_NUM_THREADS=4 \
    "$PY" -u "$M8/scripts/sample_sdd_standalone.py" \
    --checkpoint "$CKPT" --condition-npz "$COND" --output "$OUTNPZ" --weights ema \
    --batch-size 256 --steps 50 --seed "$SEED" --device cuda --conditioner-source embedded \
    --active-logit-threshold 0.0 --support-readout bernoulli \
    > "$REC" 2> "$A/generated_f01${TIER}_e${part}.err" \
    && log "part $part sampled: $(python3 -c "import json;d=json.load(open('$REC'));print('zero_frac %.4f'%d.get('generated_zero_fraction',-1), d.get('output_sha256','')[:12])" 2>/dev/null)" \
    || { log "WARN: sampling part $part failed; see the .err file"; }
done
log "sampling done for $TIER"
