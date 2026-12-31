#!/bin/bash
# P0.2 wave — chain B (GPU1): ViT-side pretraining pair, K=1→2→5→10.
# Resume-safe: see chain A header.
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=1
for k in 1 2 5 10; do
  echo "===== clip_vitb16 K=$k ====="
  python3 scripts/experiments/arm_clip_vitb16_kshot.py --k $k || exit 1
done
for k in 1 2 5 10; do
  echo "===== in_vitb16 K=$k ====="
  python3 scripts/experiments/arm_in_vitb16_kshot.py --k $k || exit 1
done
echo "CHAIN_B_DONE"
