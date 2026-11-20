#!/usr/bin/env bash
# Step 9: once EDM training AND its scoring are fully done, resume width-64 from last.pt
# on GPU 0 and score it. Never starts while EDM is still using the card.
# Author: Varun Chandra.
set -uo pipefail
source /data_new/vchandr2/miniconda3/bin/activate genai
E=/data_new/vchandr2/genai-final-project-edm/runs/edm_cifar2k
W=/data_new/vchandr2/genai-final-project
echo "[w64] $(date '+%F %T %Z') waiting for EDM training to finish"
while [ ! -f "$E/DONE" ] && [ ! -f "$E/FAILED" ]; do sleep 60; done
if [ -f "$E/FAILED" ]; then echo "[w64] EDM FAILED; not resuming width-64."; exit 1; fi
echo "[w64] EDM training done; waiting for its scoring to finish"
# the scorer writes memorization_demean.csv last
while [ ! -f "$E/memorization_demean.csv" ]; do
  pgrep -f "await_edm_then_score" >/dev/null || { echo "[w64] scorer gone without finishing; stopping."; exit 1; }
  sleep 60
done
echo "[w64] $(date '+%F %T %Z') EDM fully scored; resuming width-64 from last.pt"
cd $W && bash tools/launch_r2_width64.sh
echo "[w64] $(date '+%F %T %Z') width-64 training returned; scoring it"
cd $W && bash tools/await_w64_then_score.sh
echo "[w64] $(date '+%F %T %Z') width-64 complete"
