#!/bin/bash
# Queue watcher, GPU1: wait for P0.2 chain B to finish, re-verify it (resume-safe),
# then start wave2 GPU1 portion. pgrep pattern uses the [.] bracket trick (no self-match).
cd "$(dirname "$0")/../.."
LOG=logs/p02_chainB_20261213.log
CHAIN=scripts/runners/run_p02_chainB_gpu1.sh
echo "[watcher-gpu1] $(date) waiting for $CHAIN"
while :; do
  if grep -q CHAIN_B_DONE "$LOG" 2>/dev/null; then break; fi
  pgrep -f "run_p02_chainB_gpu1[.]sh" >/dev/null && { sleep 60; continue; }
  echo "[watcher-gpu1] $(date) chain B process gone without done marker; re-running (resume-safe)"
  bash "$CHAIN" >> "$LOG" 2>&1
  break
done
sleep 60   # let GPU memory settle
echo "[watcher-gpu1] $(date) starting wave2 gpu1"
bash scripts/runners/run_p01_wave2_gpu1.sh > logs/p01_wave2_gpu1.log 2>&1
echo "[watcher-gpu1] $(date) wave2 gpu1 finished"
sleep 60
python3 scripts/analysis/merge_gfs_20261213.py > logs/merge_gfs_gpu1.log 2>&1 || true
echo "[watcher-gpu1] $(date) starting wave3 gpu1 (grouped HPO laion2b)"
bash scripts/runners/run_p01_wave3_gpu1.sh > logs/p01_wave3_gpu1.log 2>&1
echo "[watcher-gpu1] $(date) wave3 gpu1 finished"
sleep 60
echo "[watcher-gpu1] $(date) starting wave4 gpu1 (breadth: convnext_large + efficientnet_v2_s)"
bash scripts/runners/run_p02_wave4_gpu1.sh > logs/p02_wave4_gpu1.log 2>&1
echo "[watcher-gpu1] $(date) wave4 gpu1 finished"
