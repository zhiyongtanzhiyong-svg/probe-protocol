#!/bin/bash
# Wave 4, GPU1: P0.2 breadth arms (P02 D4/A2) — convnext_large + efficientnet_v2_s, K=1→2→5→10.
# Runs AFTER wave3 (grouped HPO laion). Resume-safe per cell.
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=1
for k in 1 2 5 10; do
  echo "===== convnext_large K=$k ====="
  python3 scripts/experiments/arm_convnext_large_kshot.py --k $k || exit 1
done
for k in 1 2 5 10; do
  echo "===== efficientnet_v2_s K=$k ====="
  python3 scripts/experiments/arm_efficientnet_v2_s_kshot.py --k $k || exit 1
done
echo "WAVE4_GPU1_DONE"
