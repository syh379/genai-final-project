# Handoff: compress0.25, then compress on our own danger-zone band

Three training runs, in this order. Same recipe as compress0.5 (width 128, 4000 epochs, seed 42,
same checkpoints), only `--schedule` changes.

| run | band σ | squeeze | band on linear | band after squeeze |
|---|---|---|---|---|
| 1. `compress0.25` | (0.34, 1.595], current | 0.25 | t 100–350 (251 steps) | t 125–187 (63 steps) |
| 2. `compress0.5_dz` | (0.59, 1.90], ours | 0.5 | t 168–385 (218 steps) | t 191–299 (109 steps) |
| 3. `compress0.25_dz` | (0.59, 1.90], ours | 0.25 | t 168–385 (218 steps) | t 203–256 (54 steps) |

For reference, compress0.5 is t 116–241 (126 steps). (0.59, 1.90) is the danger-zone band for the
whole 2k subset at τ = 0.75, from `results/danger_zone/bands.csv`; see
`docs/handoff_danger_zone.md`.

## Code change (on main, pull first)
`diffusion/common.py` now has the three entries in `SCHEDULES`, and `make_scheduler` takes the
custom branch for any name starting with `compress` (it used to match only `compress0.5`).
`train.py` takes its `--schedule` choices from `SCHEDULES`, and `sample.py` / `gen_synth.py` read
the schedule from the checkpoint, so nothing else changes.

Checked: compress0.5's β are bit-identical to before; all three new schedules build with the
step counts above; ᾱ still ends at 4e-5; the largest β is 0.028 (compress0.25) and 0.031
(compress0.25_dz), vs 0.02 for linear.

## Each run
```bash
S=compress0.25            # then compress0.5_dz, then compress0.25_dz
RUN=runs/r2_width128_$S
mkdir -p $RUN
python -u tools/train_tf32.py --base 128 --subset configs/subset_2k_seed42.json --npz data/dermamnist_corrected_28.npz \
  --out $RUN --schedule $S --bs 128 --lr 1e-4 --warmup 500 --ema 0.9999 --epochs 4000 --seed 42 \
  --save_every 50 --ckpt_epochs 100,250,500,750,1000,1500,2000,2500,3000,3500,4000 2>&1 | tee -a $RUN/train.out
```
Then sample and score every checkpoint as for compress0.5 (`diffusion/sample.py`, then
`memorization/ratio.py` with and without `--demean`), and make the 791-image set for the
matched-2k classifier from the epoch-4000 checkpoint:
```bash
python tools/gen_synth.py --ckpt $RUN/ckpt_ep4000.pt --out synthetic_data/synthetic_sets_2k/${S/./} --counts 184,141,20,225,0,0,221
```
(`${S/./}` drops the dot to match `compress05`, e.g. `compress025_dz`.)

## Send back
Per run: `train.out`, the `memorization*.csv` files, the grid PNGs, and the
`synthetic_data/synthetic_sets_2k/<name>/` folder. Push to your branch as before; I'll run the classifier arms.

## Questions this answers
- Does squeezing harder (0.25 vs 0.5) delay memorization further, or stop it?
- Does squeezing our own band do better than squeezing Dodson's? Ours starts later (σ 0.59 vs
  0.34) and reaches higher (1.90 vs 1.595), so it leaves t 100–167 untouched.
