#!/usr/bin/env bash
# Score the sigmoid run once training finishes. Never during: one card, and GPU 1 is
# another user's. Author: Varun Chandra.
set -uo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project-sigmoid
export HF_HOME=/data_new/vchandr2/hf_home CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8
R=runs/r2_width128_sigmoid
echo "[watch] $(date '+%F %T %Z') waiting for $R/DONE"
while [ ! -f "$R/DONE" ] && [ ! -f "$R/FAILED" ]; do sleep 60; done
if [ -f "$R/FAILED" ]; then echo "[watch] training FAILED, scoring nothing:"; cat "$R/FAILED"; exit 1; fi
echo "[watch] $(date '+%F %T %Z') training done; sampling all 11 checkpoints"
python tools/score_checkpoints.py --run $R --once
echo "[watch] $(date '+%F %T %Z') pixel metric done; running colour-invariant"
python memorization/ratio.py $(ls -v $R/samples_ep*.npz) \
  --subset configs/subset_2k_seed42.json --npz data/dermamnist_corrected_28.npz --demean
echo "[watch] $(date '+%F %T %Z') sigmoid scoring complete"
