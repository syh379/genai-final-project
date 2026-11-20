#!/usr/bin/env bash
# Score every EDM snapshot after training finishes. No second GPU, so never during.
# Author: Varun Chandra.
set -uo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project-edm
export HF_HOME=/data_new/vchandr2/hf_home CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8
R=runs/edm_cifar2k
echo "[watch] $(date '+%F %T %Z') waiting for $R/DONE"
while [ ! -f "$R/DONE" ] && [ ! -f "$R/FAILED" ]; do sleep 60; done
if [ -f "$R/FAILED" ]; then echo "[watch] training FAILED, scoring nothing:"; cat "$R/FAILED"; exit 1; fi
echo "[watch] $(date '+%F %T %Z') training done; sampling every snapshot"
for f in $(ls -v $R/network-snapshot-*.pkl); do
  k=$(basename $f .pkl | sed 's/network-snapshot-0*//'); ep=$((k / 2))
  [ -f $R/samples_ep${ep}.npz ] || python tools/sample_edm_uncond.py --snapshot $f --n 700 --steps 18 --seed 0
done
echo "[watch] $(date '+%F %T %Z') scoring: pixel then demean"
python memorization/ratio.py $(ls -v $R/samples_ep*.npz) --subset configs/subset_cifar2k.json --npz data/cifar10_2k.npz
python memorization/ratio.py $(ls -v $R/samples_ep*.npz) --subset configs/subset_cifar2k.json --npz data/cifar10_2k.npz --demean
echo "[watch] $(date '+%F %T %Z') EDM scoring complete"
