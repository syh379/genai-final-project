#!/usr/bin/env bash
# Post-training work from docs/handoff_compress_runs.md, for all three compress runs.
# Sequential, and always on a GPU that is not currently training. Author: Varun Chandra.
set -uo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
P=/data_new/vchandr2/genai-final-project-compress2
cd $P
export HF_HOME=/data_new/vchandr2/hf_home OMP_NUM_THREADS=8
free_gpu() {  # pinned to GPU 1: GPU 0 is training compress0.25_dz
  echo 1; return
  for g in 0 1; do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)
    [ "$u" -lt 1000 ] && { echo $g; return; }
  done; echo ""
}
for S in compress0.25 compress0.5_dz compress0.25_dz; do
  R=runs/r2_width128_$S
  echo "[score] $(date '+%F %T') waiting for $R/DONE"
  while [ ! -f "$R/DONE" ] && [ ! -f "$R/FAILED" ]; do sleep 60; done
  if [ -f "$R/FAILED" ]; then echo "[score] $S FAILED, skipping"; continue; fi
  echo "[score] $(date '+%F %T') $S trained; waiting for a free GPU"
  while :; do G=$(free_gpu); [ -n "$G" ] && break; sleep 120; done
  export CUDA_VISIBLE_DEVICES=$G
  echo "[score] $(date '+%F %T') scoring $S on GPU $G"
  python tools/score_checkpoints.py --run $R --once
  python memorization/ratio.py $(ls -v $R/samples_ep*.npz) \
    --subset configs/subset_2k_seed42.json --npz data/dermamnist_corrected_28.npz --demean
  OUT=synthetic_data/synthetic_sets_2k/$(echo "$S" | tr -d '.')
  echo "[score] $(date '+%F %T') building $OUT"
  python tools/gen_synth.py --ckpt $R/ckpt_ep4000.pt --out $OUT --counts 184,141,20,225,0,0,221
  echo "[score] $(date '+%F %T') $S complete"
done
echo "[score] $(date '+%F %T') ALL THREE SCORED"
