#!/usr/bin/env bash
# Restart this host's leg of the campaign after a reboot, and do nothing if there is nothing left.
#
# The transient units the campaign runs under do not survive a reboot, but every stage it runs is
# idempotent: training resumes from checkpoint_latest.pt, a tier already at part 16 is skipped, a
# finished annotator is skipped, and a sampled set whose receipt matches its NPZ is skipped. So the
# safe recovery is simply to start this host's queue again and let each stage decide.
#
# It refuses to start a second copy if the campaign is somehow already running, and it exits quietly
# once everything this host owns is finished, so a reboot months from now costs nothing.
set -uo pipefail
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
M8=/home/sj_server_1/PBISC/immun-pbmc-fm/model_8_sparse_data_diffusion
PLAN=$M8/plans/floor01_campaign_20260923
HOST=$(hostname -s)
mkdir -p "$PLAN/logs" "$PLAN/state"
LOG=$PLAN/logs/boot_resume_${HOST}_$(date +%Y%m%dT%H%M%S).log
log() { echo "$(date +%FT%T) [boot] $*" | tee -a "$LOG"; }

# Round 1 (2026-09-23) put 2K and 6K and the shared annotator on sj_server_1 and the 15,114-gene
# panel on sj_server_2; all four finished. Round 2 (2026-09-24) adds the 3K panel, which the user
# placed on sj_server_2, so sj_server_1 has no panel of its own and only supervises. The annotator
# is the round-1 one, reused: the scoring panel is the same 1,006 genes.
case "$HOST" in
  spark-0110) TIERS="3k"; DO_ANNOTATOR=0; SUPERVISE=0 ;;
  spark-fa6b) TIERS="";   DO_ANNOTATOR=0; SUPERVISE=1 ;;
  *) log "ABORT: $HOST is not one of the campaign hosts"; exit 1 ;;
esac

if systemctl --user is-active --quiet 'f01-gpuqueue-*'; then
  log "a queue is already running on $HOST; nothing to resume"; exit 0
fi
stage=$(python3 -c "import json;print(json.load(open('$PLAN/state/gpu_queue_$HOST.json')).get('stage',''))" 2>/dev/null)
if [[ -z "${TIERS// }" ]]; then
  log "no panel is assigned to $HOST in this round; no queue to resume"
elif [[ "$stage" == "done" ]]; then
  log "this host's queue already reported done; nothing to resume"
else
  log "resuming after a restart: tiers '$TIERS', annotator=$DO_ANNOTATOR (last stage: ${stage:-none})"
  U=f01-gpuqueue-$(date +%Y%m%d%H%M%S)
  systemd-run --user --quiet --unit="$U" --working-directory="$M8" -p Restart=no -p TimeoutStartSec=infinity \
    --setenv="TIERS=$TIERS" --setenv="DO_ANNOTATOR=$DO_ANNOTATOR" /bin/bash "$PLAN/tools/gpu_queue.sh" \
    && log "started $U" || log "WARN: could not start the queue"
fi

if (( SUPERVISE )); then
  if systemctl --user is-active --quiet 'f01-supervisor-*'; then
    log "supervisor already running"
  elif [[ -s "$PLAN/RESULTS.md" ]] \
       && python3 -c "
import json,re,sys
tiers=json.load(open('$PLAN/configs/INDEX.json'))
text=open('$PLAN/RESULTS.md').read()
sys.exit(0 if all(re.search(r'^\| '+re.escape(t)+r' \|.*\| 16/16 \|', text, re.M) for t in tiers) else 1)" 2>/dev/null \
       && [[ -d "$M8/analysis/floor01_benchmark_20260923/metrics" ]] \
       && compgen -G "$M8/analysis/floor01_benchmark_20260923/metrics/summary_tidy*.csv" > /dev/null; then
    log "scores already exist; supervisor not restarted"
  else
    S=f01-supervisor-$(date +%Y%m%d%H%M%S)
    systemd-run --user --quiet --unit="$S" --working-directory="$M8" -p Restart=no -p TimeoutStartSec=infinity \
      /bin/bash "$PLAN/tools/supervisor_server1.sh" && log "started $S" || log "WARN: could not start the supervisor"
  fi
  if systemctl --user is-active --quiet 'f01-legacybern-*'; then
    log "read-out follow-on already running"
  elif [[ "$(python3 -c "import json;print(json.load(open('$PLAN/state/legacy_bern.json')).get('stage',''))" 2>/dev/null)" == "done" ]]; then
    log "read-out follow-on already finished"
  else
    B=f01-legacybern-$(date +%Y%m%d%H%M%S)
    systemd-run --user --quiet --unit="$B" --working-directory="$M8" -p Restart=no -p TimeoutStartSec=infinity \
      --setenv=MAX_WAIT_H=60 /bin/bash "$PLAN/tools/legacy_bern_followon.sh" \
      && log "started $B" || log "WARN: could not start the follow-on"
  fi
fi
log "boot resume done"
