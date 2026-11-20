#!/usr/bin/env bash
# Launch C3+C4 on GPU 1 (GPU 0 is held by an unrelated vLLM server).
# Author: Varun Chandra.
set -euo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project-c1
export HF_HOME=/data_new/vchandr2/hf_home TORCH_HOME=/data_new/vchandr2/torch_home
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8
export RUN_DIR=/data_new/vchandr2/genai-final-project-c1/runs/c3_synth
export RUN_LOG_NAME=c3_c4_18runs_20261118.log
export WORK_DIR=/data_new/vchandr2/genai-final-project-c1
export TOTAL_EPOCHS=1800
export CHILD_CMD="bash classification/run_c3_c4.sh"
exec python tools/run_with_alert.py --no-wandb
