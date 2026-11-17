#!/usr/bin/env bash
# Scorer loop for R2 width 128. Author: Varun Chandra.
set -euo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project
export HF_HOME=/data_new/vchandr2/hf_home
export CUDA_VISIBLE_DEVICES=1   # scorer runs on GPU 1; training owns GPU 0
export OMP_NUM_THREADS=8
exec python tools/score_checkpoints.py --run runs/r2_width128 --poll 120
