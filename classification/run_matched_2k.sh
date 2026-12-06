#!/usr/bin/env bash
# Matched-2k classifier runs: train on the DDPM's own 2k subset, fill rare classes to 250.
# Safe to rerun: finished runs (results.json present) are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
S="--subset configs/subset_2k_seed42.json"
SY=synthetic_sets_2k

run() {
  out=$1; shift
  [ -f "$out/results.json" ] && { echo "skip $out"; return; }
  echo "=== $out start $(date '+%F %T') ==="
  python classification/train_c1.py $S --out "$out" "$@" > /dev/null 2>"$out.err" || { echo "FAILED $out"; return; }
  rm -f "$out.err"
  python -c "import json;r=json.load(open('$out/results.json'))['test'];print('    bal_acc %.4f macro_f1 %.4f acc %.4f'%(r['balanced_acc'],r['macro_f1'],r['acc']))"
}

mkdir -p runs/m1_2k runs/m2_2k_dup runs/m3_2k runs/m4_2k
for seed in 42 43 44 45 46; do
  run runs/m1_2k/seed$seed --seed $seed
  run runs/m2_2k_dup/seed$seed --seed $seed --target_per_class 250
  for s in linear cosine gap sigmoid gamma1.5 gamma2.0 compress05 dupnoise \
           compress025 compress01 compress05_dz compress025_dz compress01_dz; do
    run runs/m3_2k/${s}_seed$seed --seed $seed --synth_images $SY/$s/images.npy --synth_labels $SY/$s/labels.npy
  done
  run runs/m4_2k/gap_seed$seed --seed $seed --synth_images $SY/gap/images.npy --synth_labels $SY/gap/labels.npy \
    --synth_drop_flag $SY/gap/flag_color.npy
done
echo "all matched-2k runs done $(date '+%F %T')"
