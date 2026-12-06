#!/usr/bin/env bash
# Sample + score the finished compress0.5 run. GPU 0. Author: Varun Chandra.
set -uo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project-compress
export HF_HOME=/data_new/vchandr2/hf_home CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8
R=runs/r2_width128_compress05
python tools/score_checkpoints.py --run $R --once
echo "=== colour-invariant ==="
python memorization/ratio.py $(ls -v $R/samples_ep*.npz) \
  --subset configs/subset_2k_seed42.json --npz data/dermamnist_corrected_28.npz --demean
echo "=== compress0.5 scoring complete $(date '+%F %T') ==="
