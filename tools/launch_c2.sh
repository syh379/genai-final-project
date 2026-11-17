#!/usr/bin/env bash
# Launch C2 (3 seeds, sequential) on GPU 1. Author: Varun Chandra.
set -euo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project-c1
export HF_HOME=/data_new/vchandr2/hf_home
export TORCH_HOME=/data_new/vchandr2/torch_home
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=8
export RUN_DIR=/data_new/vchandr2/genai-final-project-c1/runs/c2_oversample
export RUN_LOG_NAME=c2_oversample_3seeds_20261117.log
export WORK_DIR=/data_new/vchandr2/genai-final-project-c1
export TOTAL_EPOCHS=300
export CHILD_CMD="bash classification/run_seeds_c2.sh"
exec python tools/run_with_alert.py --no-wandb
