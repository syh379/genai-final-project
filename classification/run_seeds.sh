#!/usr/bin/env bash
# C1: three seeds, strictly sequential. Author: Varun Chandra.
set -euo pipefail
cd /data_new/vchandr2/genai-final-project-c1
for s in 42 43 44; do
  echo "[ALERT] C1 seed ${s} starting | $(date '+%F %T %Z')"
  echo "=== seed ${s} start $(date '+%F %T %Z') ==="
  python classification/train_c1.py --out runs/c1_resnet18/seed${s} --seed "${s}"
  echo "=== seed ${s} end   $(date '+%F %T %Z') ==="
done
echo "all three seeds done"
