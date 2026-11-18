#!/usr/bin/env bash
# Wait for the linear width-128 run to finish, then start cosine on GPU 0 -- but only if
# it finished cleanly. Author: Varun Chandra.
set -uo pipefail
LIN=/data_new/vchandr2/genai-final-project/runs/r2_width128
COS=/data_new/vchandr2/genai-final-project-cosine/runs/r2_width128_cosine
mkdir -p "$COS"
echo "[watch] $(date '+%F %T %Z') waiting for $LIN/DONE (or FAILED)"
while [ ! -f "$LIN/DONE" ] && [ ! -f "$LIN/FAILED" ]; do sleep 60; done
if [ -f "$LIN/FAILED" ]; then
  echo "[watch] $(date '+%F %T %Z') linear run FAILED -- NOT launching cosine."
  cat "$LIN/FAILED"
  echo "NOT_LAUNCHED_LINEAR_FAILED" > "$COS/NOT_LAUNCHED"
  exit 1
fi
echo "[watch] $(date '+%F %T %Z') linear DONE:"; cat "$LIN/DONE"
echo "[watch] launching cosine on GPU 0"
tmux new-session -d -s cosine \
  "bash /data_new/vchandr2/genai-final-project-cosine/tools/launch_cosine.sh 2>&1 | tee -a $COS/tmux_console.log"
sleep 20
tmux new-session -d -s cosinescore \
  "bash /data_new/vchandr2/genai-final-project-cosine/tools/launch_cosine_scorer.sh 2>&1 | tee -a $COS/scorer.log"
echo "[watch] $(date '+%F %T %Z') cosine + scorer started"
