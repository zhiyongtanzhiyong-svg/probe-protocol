#!/usr/bin/env bash
# run_factorial.sh — M2/M13 confound-resolving factorial launcher (local 4070 Ti primary).
#
# Runs the 2 new arms x 4 K under the P3b matched-budget protocol. RESUME-SAFE at two levels:
#   (cell)  a DONE marker per (arm,K) is skipped on re-run;
#   (run)   ft_common.py checkpoints every (stage,cfg,seed) the moment it is computed, so a
#           killed cell resumes exactly where it stopped — no finished work is lost.
# GPU-guarded, tee-logged, sequential on the local GPU (single stack => comparable to the
# existing arms). For remote parallelism, align the remotes to the same stack first and run a
# cross-machine parity canary (see plans/protocols/M2_M13_FACTORIAL_PREREGISTRATION.md §12).
set -uo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
LOGS="$REPO/logs"; mkdir -p "$LOGS"
MASTER="$LOGS/factorial_$(date +%Y%m%d_%H%M).log"

CELLS=(
  "arm_clip_vitb32_kshot.py 1"
  "arm_clip_vitb32_kshot.py 2"
  "arm_clip_vitb32_kshot.py 5"
  "arm_clip_vitb32_kshot.py 10"
  "arm_vitl_supervised_kshot.py 1"
  "arm_vitl_supervised_kshot.py 2"
  "arm_vitl_supervised_kshot.py 5"
  "arm_vitl_supervised_kshot.py 10"
)

gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
gpu_free() { local u; u=$(gpu_used); [[ -n "$u" && "$u" -lt 500 ]]; }

echo "factorial start $(date -u +%FT%TZ) -> $MASTER" | tee -a "$MASTER"
n_fail=0
for cell in "${CELLS[@]}"; do
  read -r script k <<< "$cell"
  name="${script%.py}_k${k}"
  log="$LOGS/${name}.log"; marker="$LOGS/${name}.status"
  if [[ -f "$marker" && "$(cat "$marker")" == "DONE" ]]; then
    echo "[$name] already DONE, skip" | tee -a "$MASTER"; continue
  fi
  # GPU guard: wait (bounded) for the card to be free before spending it.
  tries=0
  while ! gpu_free; do
    tries=$((tries+1))
    if (( tries > 30 )); then echo "[$name] GPU still busy after 30min; aborting cell" | tee -a "$MASTER"; break 2; fi
    echo "[$name] GPU busy ($(gpu_used)MiB); wait 120s" | tee -a "$MASTER"; sleep 120
  done
  echo "[$name] start $(date -u +%FT%TZ) (gpu=$(gpu_used)MiB)" | tee -a "$MASTER"
  if python3 "scripts/experiments/$script" --k "$k" 2>&1 | tee -a "$log" >> "$MASTER"; then
    echo "DONE" > "$marker"; echo "[$name] DONE" | tee -a "$MASTER"
  else
    echo "FAILED" > "$marker"; echo "[$name] FAILED (see $log)" | tee -a "$MASTER"; n_fail=$((n_fail+1))
  fi
done
if (( n_fail == 0 )); then echo "ALL CELLS DONE $(date -u +%FT%TZ)" | tee -a "$MASTER"
else echo "COMPLETED WITH $n_fail FAILURE(S) $(date -u +%FT%TZ)" | tee -a "$MASTER"; fi
echo "master log: $MASTER"
