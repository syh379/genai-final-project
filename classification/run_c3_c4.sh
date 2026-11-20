#!/usr/bin/env bash
# C3 and C4 for all three schedules, 3 seeds each, strictly sequential.
# Author: Varun Chandra.
set -euo pipefail
cd /data_new/vchandr2/genai-final-project-c1
SY=/data_new/vchandr2/genai-final-project-c1/runs/synth
echo "[queue] waiting for all three synthetic sets"
for s in gap linear cosine; do
  while [ ! -f "$SY/$s/summary.json" ]; do sleep 30; done
  echo "[queue] $s synthetic set ready"
done
for sch in linear gap cosine; do
  for seed in 42 43 44; do
    echo "[ALERT] C3 ${sch} seed ${seed} | $(date '+%F %T %Z')"
    echo "=== seed C3-${sch}-${seed} start $(date '+%F %T %Z') ==="
    python classification/train_c1.py --out runs/c3_synth/${sch}_seed${seed} --seed "${seed}" \
      --synth_images "$SY/${sch}/images.npy" --synth_labels "$SY/${sch}/labels.npy"
    echo "=== seed C3-${sch}-${seed} end   $(date '+%F %T %Z') ==="
  done
done
for sch in linear gap cosine; do
  for seed in 42 43 44; do
    echo "[ALERT] C4 ${sch} seed ${seed} | $(date '+%F %T %Z')"
    echo "=== seed C4-${sch}-${seed} start $(date '+%F %T %Z') ==="
    python classification/train_c1.py --out runs/c4_dedup/${sch}_seed${seed} --seed "${seed}" \
      --synth_images "$SY/${sch}/images.npy" --synth_labels "$SY/${sch}/labels.npy" \
      --synth_drop_flag "$SY/${sch}/flag_color.npy"
    echo "=== seed C4-${sch}-${seed} end   $(date '+%F %T %Z') ==="
  done
done
echo "all 18 runs done"
