#!/bin/bash
# Drive one minority-5 DDPM end to end on a single GPU: train, sample every
# checkpoint at gamma 1.0 and 2.0, score both with both metrics, then build the
# two synthetic sets from epoch 4000.
#
# Author: Varun Chandra.
#
#   bash tools/run_minority5.sh <schedule> <run_dir> <synth_tag> <gpu>
#
# Each step is skipped if its output already exists, so the script can be
# re-run after an interruption without redoing finished work. It is pinned to
# one GPU for its whole life, so the two runs never contend for a card.
set -u
S=$1; RUN=$2; TAG=$3; GPU=$4
REPO=/data_new/vchandr2/genai-final-project-minority5
SUB=configs/subset_minority5.json
G=${RUN}_gamma2.0
SY=synthetic_data/synthetic_sets_minority5
EPOCHS="100 250 500 750 1000 1500 2000 2500 3000 3500 4000"

source /data_new/vchandr2/miniconda3/etc/profile.d/conda.sh
conda activate genai
export HF_HOME=/data_new/vchandr2/hf_home
export CUDA_VISIBLE_DEVICES=$GPU
cd "$REPO"
mkdir -p "$RUN" "$G" "$SY"

say(){ echo "[$(date +%H:%M:%S)] == $* =="; }
say "schedule=$S run=$RUN gpu=$GPU  $(python -c 'import torch;print(torch.cuda.get_device_name(0))')"

# ---- 1. train -------------------------------------------------------------
if [ -f "$RUN/ckpt_ep4000.pt" ]; then
  say "train: ckpt_ep4000.pt already present, skipping"
else
  say "train 4000 epochs"
  python -u tools/train_tf32.py --base 128 --subset $SUB \
    --npz data/dermamnist_corrected_28.npz --out "$RUN" --schedule "$S" \
    --bs 128 --lr 1e-4 --warmup 500 --ema 0.9999 --epochs 4000 --seed 42 \
    --save_every 50 \
    --ckpt_epochs 100,250,500,750,1000,1500,2000,2500,3000,3500,4000 \
    2>&1 | tee -a "$RUN/train.out"
  [ -f "$RUN/ckpt_ep4000.pt" ] || { echo "FAILED: no ckpt_ep4000.pt"; exit 1; }
fi

# ---- 2. sample every checkpoint at both gammas ----------------------------
for e in $EPOCHS; do
  [ -f "$RUN/ckpt_ep$e.pt" ] || { echo "MISSING $RUN/ckpt_ep$e.pt"; exit 1; }
  if [ ! -f "$RUN/samples_ep$e.npz" ]; then
    say "sample ep$e gamma 1.0"
    python diffusion/sample.py --ckpt "$RUN/ckpt_ep$e.pt" --classes 0,1,2,3,6
  fi
  if [ ! -f "$G/samples_ep${e}_g2.0.npz" ]; then
    say "sample ep$e gamma 2.0"
    python diffusion/sample.py --ckpt "$RUN/ckpt_ep$e.pt" --classes 0,1,2,3,6 \
      --gamma 2.0 --out "$G/samples_ep$e.npz"
  fi
done

# ---- 3. score -------------------------------------------------------------
say "score gamma 1.0"
python memorization/ratio.py $(ls -v "$RUN"/samples_ep*.npz) --subset $SUB
python memorization/ratio.py $(ls -v "$RUN"/samples_ep*.npz) --subset $SUB --demean
say "score gamma 2.0"
python memorization/ratio.py $(ls -v "$G"/samples_ep*_g2.0.npz) --subset $SUB --out "$G/memorization.csv"
python memorization/ratio.py $(ls -v "$G"/samples_ep*_g2.0.npz) --subset $SUB --demean --out "$G/memorization_demean.csv"

# ---- 4. synthetic sets from epoch 4000 ------------------------------------
for g in 1.0 2.0; do
  if [ -f "$SY/${TAG}_g$g/summary.json" ]; then
    say "synth ${TAG}_g$g already present, skipping"
  else
    say "synth ${TAG}_g$g"
    python tools/gen_synth.py --ckpt "$RUN/ckpt_ep4000.pt" --subset $SUB \
      --gamma $g --out "$SY/${TAG}_g$g"
  fi
done

say "DONE $RUN"
