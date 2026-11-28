#!/usr/bin/env bash
# Score the width-64 control once training finishes, so sampling never contends with it.
# Author: Varun Chandra.
set -uo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project
export HF_HOME=/data_new/vchandr2/hf_home CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8
R=runs/r2_width64
echo "[watch] $(date '+%F %T %Z') waiting for $R/DONE"
while [ ! -f "$R/DONE" ] && [ ! -f "$R/FAILED" ]; do sleep 60; done
if [ -f "$R/FAILED" ]; then echo "[watch] training FAILED, not scoring:"; cat "$R/FAILED"; exit 1; fi
echo "[watch] $(date '+%F %T %Z') training done, sampling all checkpoints"
python tools/score_checkpoints.py --run $R --once
echo "[watch] $(date '+%F %T %Z') pixel metric done; running colour-invariant"
python memorization/ratio.py $(ls -v $R/samples_ep*.npz) \
  --subset configs/subset_2k_seed42.json --npz data/dermamnist_corrected_28.npz --demean
python tools/c1_agreement.py /data_new/vchandr2/genai-final-project/$R
echo "[watch] $(date '+%F %T %Z') all scoring complete"
