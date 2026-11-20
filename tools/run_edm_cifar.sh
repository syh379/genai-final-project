#!/usr/bin/env bash
# Gu et al. EDM on a 2k CIFAR-10 subset, unconditional, single A5000.
# Author: Varun Chandra.
#
# Every training flag matches edm/run_edm.sh (her DermaMNIST run). The differences are the
# ones the experiment calls for, not hardware:
#   --cond=0        hers is --cond=1
#   --data=...      CIFAR 2k zip from Gu's dataset_size.py, hers is the DermaMNIST zip
# plus paths under /data_new. --batch-gpu stays 128 (4 accumulation passes to batch 512).
set -eo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
cd /data_new/vchandr2/genai-final-project-edm
R=${R:-/data_new/vchandr2/genai-final-project-edm/runs/edm_cifar2k}
DATA=/data_new/vchandr2/genai-final-project-edm/data/edm/cifar10_2k.zip
EPOCHS=${EPOCHS:-100,250,500,750,1000,1500,2000,2500,3000,3500,4000}
DUR=${DUR:-200}
mkdir -p $R
RESUME=""
[ -f $R/training-state.pt ] && RESUME="--resume=$R/training-state.pt"
cd edm && exec torchrun --standalone --nproc_per_node=1 train.py \
    --outdir=$R --nosubdir --data=$DATA \
    --cond=0 --arch=ddpmpp --precond=vp --num-blocks=2 --num-channels=128 \
    --augment=0 --window-size=0 --fp16=False \
    --batch=512 --batch-gpu=${BGPU:-128} --lr=2e-4 --seed=42 --duration=$DUR \
    --snap-epochs=$EPOCHS --tick=2 --dump=50 $RESUME
