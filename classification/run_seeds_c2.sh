#!/usr/bin/env bash
# C2: three seeds, strictly sequential, oversampled to 1000/class. Author: Varun Chandra.
set -euo pipefail
cd /data_new/vchandr2/genai-final-project-c1
for s in 42 43 44; do
  echo "[ALERT] C2 seed ${s} starting | $(date '+%F %T %Z')"
  echo "=== seed ${s} start $(date '+%F %T %Z') ==="
  python classification/train_c1.py --out runs/c2_oversample/seed${s} --seed "${s}" \
    --target_per_class 1000
  echo "=== seed ${s} end   $(date '+%F %T %Z') ==="
done
echo "all three seeds done"
