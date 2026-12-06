#!/usr/bin/env bash
# Pre-generate the gamma 2.0 samples on GPU 1 so Cady's score_gamma_curves.sh (running on
# GPU 0) skips them via its own resume check and the two gammas run in parallel.
# Her script is not modified. Author: Varun Chandra.
set -uo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project-gamma
export HF_HOME=/data_new/vchandr2/hf_home OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=1
CK=/data_new/vchandr2/genai-final-project/runs/r2_width128
G=runs/r2_width128_gamma2.0; S=$G/.staging
mkdir -p $G $S
for e in 4000 3500 3000 2500 2000 1500 1000 750 500 250 100; do
  [ -f $G/samples_ep${e}_g2.0.npz ] && continue
  echo "=== pregen gamma 2.0 epoch $e  $(date '+%F %T') ==="
  python diffusion/sample.py --ckpt $CK/ckpt_ep$e.pt --gamma 2.0 --n_per_class 100 --bs 350 \
    --steps 1000 --seed 0 --out $S/samples_ep$e.npz || { echo "  FAILED $e"; continue; }
  for f in $S/samples_ep${e}_g2.0.*; do [ -e "$f" ] && mv -f "$f" $G/; done
done
rmdir $S 2>/dev/null
echo "=== pregen gamma 2.0 done $(date '+%F %T') ==="
