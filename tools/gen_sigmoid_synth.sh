#!/usr/bin/env bash
# Generate the sigmoid synthetic set on GPU 1, same counts/seed as the other three.
# Author: Varun Chandra.
set -uo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project-compress
export HF_HOME=/data_new/vchandr2/hf_home CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8
python tools/gen_synth.py \
  --ckpt /data_new/vchandr2/genai-final-project-sigmoid/runs/r2_width128_sigmoid/ckpt_ep4000.pt \
  --out synthetic_data/synthetic_sets/sigmoid
echo "=== sigmoid synthetic set complete $(date '+%F %T') ==="
