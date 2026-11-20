#!/usr/bin/env bash
# GPU 0 is occupied by an unrelated vLLM server, so linear and cosine queue behind gap on
# GPU 1 instead. Author: Varun Chandra.
set -euo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project
export HF_HOME=/data_new/vchandr2/hf_home OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=1
SY=/data_new/vchandr2/genai-final-project-c1/runs/synth
echo "[queue] waiting for gap generation to finish"
while [ ! -f "$SY/gap/summary.json" ]; do sleep 30; done
echo "[queue] gap done at $(date '+%F %T %Z'); starting linear"
python tools/gen_synth.py --ckpt /data_new/vchandr2/genai-final-project/runs/r2_width128/ckpt_ep4000.pt --out $SY/linear
echo "[queue] linear done at $(date '+%F %T %Z'); starting cosine"
python tools/gen_synth.py --ckpt /data_new/vchandr2/genai-final-project-cosine/runs/r2_width128_cosine/ckpt_ep4000.pt --out $SY/cosine
echo "[queue] all generation done at $(date '+%F %T %Z')"
