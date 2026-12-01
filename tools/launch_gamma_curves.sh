#!/usr/bin/env bash
# Run Cady's tools/score_gamma_curves.sh unmodified, with the genai env active, on GPU 0.
# Author: Varun Chandra.
set -euo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project-gamma
export HF_HOME=/data_new/vchandr2/hf_home OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0
export CK=/data_new/vchandr2/genai-final-project/runs/r2_width128
exec bash tools/score_gamma_curves.sh
