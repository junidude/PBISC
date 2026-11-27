#!/usr/bin/env bash
# Thermal gate for the unattended campaign. Prints a verdict and exits 0 when the GPU of this host
# may take new work, 1 otherwise.
#
# The campaign runs for days without anyone watching, so a GPU that creeps up under sustained load
# must be allowed to cool rather than be pushed. HOT (default 75 C) is the ceiling the user set;
# once reached, this gate refuses until the card falls back to RESUME (default 65 C), which gives a
# real cooling interval instead of oscillating at the ceiling. A single hot reading can be a
# transient, so the decision uses the maximum of SAMPLES readings one second apart.
#
#   env: HOT (75), RESUME (65), SAMPLES (5), STATE (per-host cooldown flag)
set -uo pipefail
HOT="${HOT:-75}"; RESUME="${RESUME:-65}"; SAMPLES="${SAMPLES:-5}"
STATE="${STATE:-/run/user/$(id -u)/floor01_thermal_cooling}"

max=0
for ((i = 0; i < SAMPLES; i++)); do
  t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | tr -dc '0-9')
  [[ -z "$t" ]] && t=999
  (( t > max )) && max=$t
  (( i + 1 < SAMPLES )) && sleep 1
done

if [[ -f "$STATE" ]]; then
  # already cooling: stay refused until the card is back under the resume mark
  if (( max <= RESUME )); then
    rm -f "$STATE"
    echo "cooled to ${max}C (<= ${RESUME}C resume mark); releasing"
    exit 0
  fi
  echo "cooling: ${max}C still above the ${RESUME}C resume mark"
  exit 1
fi

if (( max >= HOT )); then
  : > "$STATE"
  echo "hot: ${max}C reached the ${HOT}C ceiling; entering cooldown until ${RESUME}C"
  exit 1
fi
echo "ok: ${max}C"
exit 0
