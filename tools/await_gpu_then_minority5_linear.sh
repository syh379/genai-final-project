#!/bin/bash
# Wait for a GPU with no foreign job on it, then start the minority-5 linear run there.
#
# Author: Varun Chandra.
#
# GPU 0 was claimed by another user's job seconds before this run was launched, so the
# linear DDPM could not start alongside compress0.1 as the handoff assumed. This waiter
# takes whichever card frees first -- GPU 0 when that job ends, or GPU 1 when our own
# compress0.1 run finishes. It is the only thing probing for a card, so the two runs
# cannot both claim the same one.
#
# NOTE: an earlier version ended the launch line with `exec ... | tee`. exec does not
# replace the shell when it heads a pipeline, so when the run finished the while loop
# resumed and restarted the whole script every ~5 min, re-running the scoring each time.
# It was stopped by pid once noticed. The outputs are deterministic and were verified
# intact, but the launch now exits explicitly instead of relying on exec.
set -u
REPO=/data_new/vchandr2/genai-final-project-minority5
MINE=$(whoami)
LOG=$REPO/runs/logs/min5_linear_waiter.log
cd "$REPO"

free_gpu(){
  for g in 0 1; do
    uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g=$g '$1==g{print $2}')
    busy=0
    while IFS=', ' read -r u pid mem; do
      [ "$u" = "$uuid" ] && busy=1
    done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader)
    if [ $busy -eq 0 ]; then echo $g; return 0; fi
  done
  return 1
}

echo "[$(date +%F' '%T)] waiting for a free GPU" | tee -a "$LOG"
while true; do
  if g=$(free_gpu); then
    echo "[$(date +%F' '%T)] GPU $g is free, starting linear there" | tee -a "$LOG"
    bash tools/run_minority5.sh linear runs/r2_width128_minority5 linear "$g" \
      2>&1 | tee -a "$REPO/runs/logs/min5_linear.log"
    exit $?
  fi
  sleep 300
done
