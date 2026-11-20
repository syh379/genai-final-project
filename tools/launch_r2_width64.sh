#!/usr/bin/env bash
# Width-64 matched control on GPU 0. Author: Varun Chandra.
set -euo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project
export HF_HOME=/data_new/vchandr2/hf_home
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8
export RUN_DIR=/data_new/vchandr2/genai-final-project/runs/r2_width64
export RUN_LOG_NAME=r2_width64_train_20261119.log
export TOTAL_EPOCHS=4000
export WORK_DIR=/data_new/vchandr2/genai-final-project
export CHILD_CMD="python tools/train_tf32.py \
  --base 64 \
  --subset configs/subset_2k_seed42.json \
  --npz data/dermamnist_corrected_28.npz \
  --out runs/r2_width64 \
  --schedule linear --bs 128 --lr 1e-4 --warmup 500 --ema 0.9999 \
  --epochs 4000 --seed 42 --save_every 50 \
  --ckpt_epochs 100,250,500,750,1000,1500,2000,2500,3000,3500,4000"
exec python tools/run_with_alert.py --no-wandb
