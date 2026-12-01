#!/usr/bin/env bash
# Queue the remaining compress runs onto whichever GPU frees first, max two at a time.
# GPU 0 currently holds an unrelated job of Varun's; this never touches it.
# Author: Varun Chandra.
set -uo pipefail
P=/data_new/vchandr2/genai-final-project-compress2
free_gpu() {  # echo a gpu index that is both idle and not running one of OUR compress runs
  for g in 1 0; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)
    if [ "$used" -lt 1000 ]; then echo $g; return; fi
  done
  echo ""
}
for S in compress0.5_dz compress0.25_dz; do
  echo "[queue] $(date '+%F %T') waiting for a free GPU for $S"
  while :; do g=$(free_gpu); [ -n "$g" ] && break; sleep 120; done
  echo "[queue] $(date '+%F %T') starting $S on GPU $g"
  TN=$(echo "$S" | tr -d "."); tmux new-session -d -s "$TN" "bash $P/tools/launch_compress_run.sh $g $S 2>&1 | tee -a $P/runs/r2_width128_$S/tmux_console.log"
  sleep 180   # let it claim the card before testing again
done
echo "[queue] $(date '+%F %T') all three launched"
