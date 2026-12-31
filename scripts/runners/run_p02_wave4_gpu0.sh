#!/bin/bash
# Wave 4, GPU0: P0.2 breadth arms (P02 D4/A2) — convnext_base + swin_b, K=1→2→5→10.
# Runs AFTER wave3 (grouped HPO dfn). Resume-safe per cell.
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=0
for k in 1 2 5 10; do
  echo "===== convnext_base K=$k ====="
  python3 scripts/experiments/arm_convnext_base_kshot.py --k $k || exit 1
done
for k in 1 2 5 10; do
  echo "===== swin_b K=$k ====="
  python3 scripts/experiments/arm_swin_b_kshot.py --k $k || exit 1
done
echo "WAVE4_GPU0_DONE"
