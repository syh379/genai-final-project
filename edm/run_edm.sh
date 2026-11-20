#!/bin/bash
# Gu et al.'s conditional DDPM++/VP setup (batch 512, LR 2e-4) on our 2k subset, seed 42, 4000 epochs.
# Safe to rerun: resumes from training-state.pt (saved every 50 epochs) and skips snapshots already sampled.
set -eo pipefail
cd "$(dirname "$0")/.."
R=${1:-runs/edm_2k}
DATA=data/edm/subset_2k_seed42.zip
EPOCHS="100,250,500,750,1000,1500,2000,2500,3000,3500,4000"

[ -f $DATA ] || python3 edm/make_dataset.py --out $DATA
mkdir -p $R
R=$(cd $R && pwd)
DATA=$(pwd)/$DATA
RESUME=""
[ -f $R/training-state.pt ] && RESUME="--resume=$R/training-state.pt"

(cd edm && torchrun --standalone --nproc_per_node=1 train.py --outdir=$R --nosubdir --data=$DATA \
    --cond=1 --arch=ddpmpp --precond=vp --num-blocks=2 --num-channels=128 \
    --augment=0 --window-size=0 --fp16=False \
    --batch=512 --batch-gpu=128 --lr=2e-4 --seed=42 --duration=200 \
    --snap-epochs=$EPOCHS --tick=2 --dump=50 $RESUME) 2>&1 | tee -a $R/train.out

for f in $R/network-snapshot-*.pkl; do
    k=$(basename $f .pkl | sed 's/network-snapshot-0*//')
    [ -f $R/samples_ep$((k / 2)).npz ] || python3 edm/sample.py --snapshot $f
done
python3 memorization/ratio.py $R/samples_ep*.npz --subset configs/subset_2k_seed42.json
python3 memorization/ratio.py $R/samples_ep*.npz --subset configs/subset_2k_seed42.json --demean
