#!/bin/bash
# Safe to rerun: training resumes from last.pt and sampled checkpoints are skipped.
set -e
cd "$(dirname "$0")/.."
R=${1:-runs/linear_2k}
mkdir -p $R
EPOCHS="100 250 500 750 1000 1500 2000 2500 3000 3500 4000"

python3 -u diffusion/train.py --subset configs/subset_2k_seed42.json --out $R \
    --ckpt_epochs $(echo $EPOCHS | tr ' ' ,) >> $R/train.out 2>&1
for e in $EPOCHS; do
    [ -f $R/samples_ep$e.npz ] || python3 diffusion/sample.py --ckpt $R/ckpt_ep$e.pt
done
python3 diffusion/plot_loss.py $R --out $R/loss.png
python3 memorization/ratio.py $R/samples_ep*.npz --subset configs/subset_2k_seed42.json
python3 memorization/ratio.py $R/samples_ep*.npz --subset configs/subset_2k_seed42.json --demean
