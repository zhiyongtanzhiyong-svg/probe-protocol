#!/bin/bash
# Wave 3, GPU1: P0.1 full grouped HPO — LAION-2B (9 cfg x 3 seeds + 15 seeds, per fold).
# SEPARATE ckpt/out per GPU (whole-dict rewrite race — see wave2 gpu0 header).
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=1
python3 scripts/experiments/grouped_hpo_clip_20261213.py --which laion2b \
  --ckpt data/.ckpt_grouped_hpo_clip_20261213_gpu1.json \
  --out  results/grouped_hpo_clip_laion_20261213.json || exit 1
echo "WAVE3_GPU1_DONE"
