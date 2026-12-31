#!/bin/bash
# Queue watcher, GPU0: wait for P0.2 chain A to finish, re-verify it (resume-safe:
# completed cells skip, crashed cells resume), then start wave2 GPU0 portion.
# NOTE: pgrep pattern uses the [.] bracket trick so it does not match THIS shell
# (protocol-0 anti-pattern: self-match).
cd "$(dirname "$0")/../.."
LOG=logs/p02_chainA_20261213.log
CHAIN=scripts/runners/run_p02_chainA_gpu0.sh
echo "[watcher-gpu0] $(date) waiting for $CHAIN"
while :; do
  if grep -q CHAIN_A_DONE "$LOG" 2>/dev/null; then break; fi
  pgrep -f "run_p02_chainA_gpu0[.]sh" >/dev/null && { sleep 60; continue; }
  echo "[watcher-gpu0] $(date) chain A process gone without done marker; re-running (resume-safe)"
  bash "$CHAIN" >> "$LOG" 2>&1
  break
done
sleep 60   # let GPU memory settle
echo "[watcher-gpu0] $(date) starting wave2 gpu0"
bash scripts/runners/run_p01_wave2_gpu0.sh > logs/p01_wave2_gpu0.log 2>&1
echo "[watcher-gpu0] $(date) wave2 gpu0 finished"
sleep 60
python3 scripts/analysis/merge_gfs_20261213.py > logs/merge_gfs_gpu0.log 2>&1 || true
echo "[watcher-gpu0] $(date) starting wave3 gpu0 (grouped HPO dfn_clip)"
bash scripts/runners/run_p01_wave3_gpu0.sh > logs/p01_wave3_gpu0.log 2>&1
echo "[watcher-gpu0] $(date) wave3 gpu0 finished"
