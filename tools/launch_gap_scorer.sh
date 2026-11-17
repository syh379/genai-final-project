#!/usr/bin/env bash
# Scorer for the gap run, GPU 1. Author: Varun Chandra.
set -euo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project-gap
export HF_HOME=/data_new/vchandr2/hf_home
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=8
exec python tools/score_checkpoints.py --run runs/r2_width128_gap --poll 120
