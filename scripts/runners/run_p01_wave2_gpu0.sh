#!/bin/bash
# Wave 2, GPU0 portion: P0.1 grouped few-shot, light K's (1,2,5), all 3 arms.
# SEPARATE ckpt/out per GPU — two processes must never share a checkpoint file
# (whole-dict rewrite race clobbers the other process's cells; found 2026-12-13).
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=0
for k in 1 2 5; do
  echo "===== grouped_fewshot K=$k ====="
  python3 scripts/experiments/grouped_fewshot_canonical_20261213.py --k $k --which all \
    --ckpt data/.ckpt_gfs_20261213_gpu0.json \
    --out  results/grouped_fewshot_canonical_20261213_gpu0.json || exit 1
done
echo "WAVE2_GPU0_DONE"
