#!/usr/bin/env bash
# Rescore existing EDM snapshots with 10,000 samples from Gu's own generate_edm.py,
# then score the same images with Gu's calc_knn and with our ratio.py (pixel + demean).
# No training. Author: Varun Chandra.
#   tools/rescore10k.sh <gpu> <kimg> [<kimg> ...]
set -uo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
GPU=$1; shift
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 HF_HOME=/data_new/vchandr2/hf_home
P=/data_new/vchandr2/genai-final-project-edm
G=/data_new/vchandr2/scratch/diffmem
R=$P/runs/edm_cifar2k
OUT=$R/rescore10k
REF=$P/data/edm/cifar10_2k.zip
mkdir -p $OUT
for K in "$@"; do
  PKL=$R/network-snapshot-$K.pkl
  EP=$(python -c "print(round($((10#$K)) * 1000 / 2000))")
  D=$OUT/ep$EP
  echo "=== [gpu$GPU] snapshot $K -> epoch $EP ==="
  if [ ! -f $D/done.marker ]; then
    rm -rf $D/imgs; mkdir -p $D/imgs
    (cd $G && torchrun --standalone --nproc_per_node=1 --master_port=$((29600+GPU)) \
       generate_edm.py --network=$PKL --outdir=$D/imgs --seeds=0-9999 --subdirs --batch=512) \
       >$D/generate.log 2>&1 || { echo "  GENERATE FAILED"; continue; }
    n=$(find $D/imgs -name '*.png' | wc -l); echo "  generated $n PNGs"
    [ "$n" -eq 10000 ] || { echo "  WRONG COUNT $n"; continue; }
    python $P/tools/pngs_to_npz.py $D/imgs $D/samples.npz $EP || continue
    # Gu's metric, his code
    (cd $G && torchrun --standalone --nproc_per_node=1 --master_port=$((29700+GPU)) \
       $P/tools/gu_knn.py $D/imgs $REF $D/gu.log $D/gu_knn.npz 10000) \
       >>$D/generate.log 2>&1 || { echo "  GU KNN FAILED"; continue; }
    touch $D/done.marker
  else
    echo "  already done, skipping"
  fi
done
echo "[gpu$GPU] all assigned snapshots finished"
