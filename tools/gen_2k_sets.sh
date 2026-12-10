#!/usr/bin/env bash
# Cady's three 791-image sets: gamma 1.5 / 2.0 on linear w128, plus compress0.5 at gamma 1.
# Author: Varun Chandra.
set -uo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project-compress
export HF_HOME=/data_new/vchandr2/hf_home OMP_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=$1
C=184,141,20,225,0,0,221
LIN=/data_new/vchandr2/genai-final-project/runs/r2_width128/ckpt_ep4000.pt
CMP=/data_new/vchandr2/genai-final-project-compress/runs/r2_width128_compress05/ckpt_ep4000.pt
case "$2" in
  gammas)
    python tools/gen_synth.py --ckpt $LIN --gamma 1.5 --out synthetic_data/synthetic_sets_2k/gamma1.5 --counts $C
    python tools/gen_synth.py --ckpt $LIN --gamma 2.0 --out synthetic_data/synthetic_sets_2k/gamma2.0 --counts $C ;;
  compress)
    python tools/gen_synth.py --ckpt $CMP --out synthetic_data/synthetic_sets_2k/compress05 --counts $C ;;
esac
echo "=== $2 done $(date '+%F %T') ==="
