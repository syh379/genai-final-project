#!/usr/bin/env bash
# Launch the EDM CIFAR run on GPU 0 under the watchdog. Author: Varun Chandra.
set -euo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project-edm
export HF_HOME=/data_new/vchandr2/hf_home TORCH_HOME=/data_new/vchandr2/torch_home
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8
export RUN_DIR=/data_new/vchandr2/genai-final-project-edm/runs/edm_cifar2k
export RUN_LOG_NAME=edm_cifar2k_train_20261119.log
export WORK_DIR=/data_new/vchandr2/genai-final-project-edm
export TOTAL_EPOCHS=4000
export CHILD_CMD="bash tools/run_edm_cifar.sh"
exec python tools/run_with_alert.py --no-wandb
