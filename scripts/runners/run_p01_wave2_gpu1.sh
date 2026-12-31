#!/bin/bash
# Wave 2, GPU1 portion: P0.1 grouped few-shot, heavy K=10, all 3 arms.
# SEPARATE ckpt/out per GPU (whole-dict rewrite race — see wave2 gpu0 header).
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=1
python3 scripts/experiments/grouped_fewshot_canonical_20261213.py --k 10 --which all \
  --ckpt data/.ckpt_gfs_20261213_gpu1.json \
  --out  results/grouped_fewshot_canonical_20261213_gpu1.json || exit 1
echo "WAVE2_GPU1_DONE"
