#!/usr/bin/env bash
# Memorization curves for γ 1.5 and γ 2.0: sample every linear width-128 checkpoint with γ,
# then score pixel and colour-invariant. Same settings as the γ sweep (700 samples, seed 0, 1000 steps).
#   CK=/path/to/runs/r2_width128 bash tools/score_gamma_curves.sh
# Resumable: existing samples are skipped. About 10 min per checkpoint on an A5000, ~4 h total.
set -uo pipefail
cd "$(dirname "$0")/.."
CK=${CK:-runs/r2_width128}
for g in 1.5 2.0; do
  G=runs/r2_width128_gamma$g
  mkdir -p $G
  for e in 100 250 500 750 1000 1500 2000 2500 3000 3500 4000; do
    [ -f $G/samples_ep${e}_g$g.npz ] && continue
    echo "=== gamma $g epoch $e  $(date '+%F %T') ==="
    python diffusion/sample.py --ckpt $CK/ckpt_ep$e.pt --gamma $g --n_per_class 100 --bs 350 --steps 1000 --seed 0 \
      --out $G/samples_ep$e.npz || echo "  FAILED gamma $g epoch $e"
  done
  python memorization/ratio.py $(ls -v $G/samples_ep*_g$g.npz) --subset configs/subset_2k_seed42.json --out $G/memorization.csv
  python memorization/ratio.py $(ls -v $G/samples_ep*_g$g.npz) --subset configs/subset_2k_seed42.json --demean \
    --out $G/memorization_demean.csv
done
echo "=== gamma curves done $(date '+%F %T') ==="
