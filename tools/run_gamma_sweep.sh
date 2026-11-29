#!/usr/bin/env bash
# Gamma sweep on the linear width-128 epoch-4000 checkpoint. Sampling only, GPU 1.
# Author: Varun Chandra.
set -uo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project-compress
export HF_HOME=/data_new/vchandr2/hf_home CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8
CK=/data_new/vchandr2/genai-final-project/runs/r2_width128/ckpt_ep4000.pt
G=/data_new/vchandr2/genai-final-project-compress/runs/gamma_sweep
mkdir -p $G
for g in 1.0 0.8 1.2 1.5 2.0; do
  echo "=== gamma $g  $(date '+%F %T') ==="
  [ -f $G/g$g.npz ] || python diffusion/sample.py --ckpt $CK --gamma $g \
      --n_per_class 100 --bs 350 --steps 1000 --seed 0 --out $G/g$g.npz || echo "  FAILED g=$g"
done
echo "=== scoring: pixel then colour-invariant ==="
python memorization/ratio.py $G/g*.npz --subset configs/subset_2k_seed42.json \
  --npz data/dermamnist_corrected_28.npz --out $G/memorization.csv
python memorization/ratio.py $G/g*.npz --subset configs/subset_2k_seed42.json \
  --npz data/dermamnist_corrected_28.npz --demean --out $G/memorization_demean.csv
echo "=== gamma sweep complete $(date '+%F %T') ==="
