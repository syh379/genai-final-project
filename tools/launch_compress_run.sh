#!/usr/bin/env bash
# One compress run, exact command from docs/handoff_compress_runs.md. Author: Varun Chandra.
#   tools/launch_compress_run.sh <gpu> <schedule>
set -euo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project-compress2
S=$2
export HF_HOME=/data_new/vchandr2/hf_home CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=8
export RUN_DIR=/data_new/vchandr2/genai-final-project-compress2/runs/r2_width128_$S
export RUN_LOG_NAME=r2_width128_$S
export TOTAL_EPOCHS=4000
export WORK_DIR=/data_new/vchandr2/genai-final-project-compress2
mkdir -p $RUN_DIR
export CHILD_CMD="python -u tools/train_tf32.py --base 128 --subset configs/subset_2k_seed42.json --npz data/dermamnist_corrected_28.npz \
  --out runs/r2_width128_$S --schedule $S --bs 128 --lr 1e-4 --warmup 500 --ema 0.9999 --epochs 4000 --seed 42 \
  --save_every 50 --ckpt_epochs 100,250,500,750,1000,1500,2000,2500,3000,3500,4000"
exec python tools/run_with_alert.py --no-wandb
