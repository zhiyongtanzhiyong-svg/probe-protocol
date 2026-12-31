#!/bin/bash
# P0.2 wave — chain A (GPU0): CNN-side pretraining pair, K=1→2→5→10.
# Resume-safe: every (cfg, seed) run is checkpointed under data/.ckpt_<arm>_k<K>.json;
# a killed chain simply re-executes this script and skips completed cells.
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=0
for k in 1 2 5 10; do
  echo "===== clip_rn50 K=$k ====="
  python3 scripts/experiments/arm_clip_rn50_kshot.py --k $k || exit 1
done
for k in 1 2 5 10; do
  echo "===== in_rn50 K=$k ====="
  python3 scripts/experiments/arm_in_rn50_kshot.py --k $k || exit 1
done
echo "CHAIN_A_DONE"
