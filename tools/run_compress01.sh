#!/usr/bin/env bash
# Train, then sample+score, then build the 791-image set -- one schedule, one GPU, in sequence.
# Keeping each run's scoring on the GPU it trained on avoids the double-booking that cost us
# a 2x slowdown on the compress0.25_dz run. Author: Varun Chandra.
#   tools/run_compress01.sh <gpu> <schedule>
set -uo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
P=/data_new/vchandr2/genai-final-project-c01
cd $P
G=$1; S=$2; R=runs/r2_width128_$S
mkdir -p $R
export HF_HOME=/data_new/vchandr2/hf_home CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=8
export RUN_DIR=$P/$R RUN_LOG_NAME=train.out TOTAL_EPOCHS=4000 WORK_DIR=$P
export CHILD_CMD="python -u tools/train_tf32.py --base 128 --subset configs/subset_2k_seed42.json \
  --npz data/dermamnist_corrected_28.npz --out $R --schedule $S \
  --bs 128 --lr 1e-4 --warmup 500 --ema 0.9999 --epochs 4000 --seed 42 --save_every 50 \
  --ckpt_epochs 100,250,500,750,1000,1500,2000,2500,3000,3500,4000"
python tools/run_with_alert.py --no-wandb
[ -f $R/DONE ] || { echo "[$S] training did not finish cleanly; not scoring"; exit 1; }
echo "[$S] $(date '+%F %T') training done; sampling + scoring on GPU $G"
python tools/score_checkpoints.py --run $R --once
python memorization/ratio.py $(ls -v $R/samples_ep*.npz) --subset configs/subset_2k_seed42.json \
  --npz data/dermamnist_corrected_28.npz --demean
python tools/gen_synth.py --ckpt $R/ckpt_ep4000.pt --out synthetic_data/synthetic_sets_2k/$(echo $S | tr -d '.') \
  --counts 184,141,20,225,0,0,221
echo "[$S] $(date '+%F %T') COMPLETE"
