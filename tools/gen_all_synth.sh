#!/usr/bin/env bash
# Generate C3/C4 synthetic sets. Author: Varun Chandra.
set -euo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project
export HF_HOME=/data_new/vchandr2/hf_home OMP_NUM_THREADS=8
SY=/data_new/vchandr2/genai-final-project-c1/runs/synth
case "$1" in
  gpu0) export CUDA_VISIBLE_DEVICES=0
        python tools/gen_synth.py --ckpt /data_new/vchandr2/genai-final-project/runs/r2_width128/ckpt_ep4000.pt --out $SY/linear
        python tools/gen_synth.py --ckpt /data_new/vchandr2/genai-final-project-cosine/runs/r2_width128_cosine/ckpt_ep4000.pt --out $SY/cosine ;;
  gpu1) export CUDA_VISIBLE_DEVICES=1
        python tools/gen_synth.py --ckpt /data_new/vchandr2/genai-final-project-gap/runs/r2_width128_gap/ckpt_ep4000.pt --out $SY/gap ;;
esac
echo "DONE $1"
