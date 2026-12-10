# Handoff: compress0.1 on both bands

Two more training runs, same recipe as the other compress runs (width 128, 4000 epochs, seed 42,
same checkpoints); only `--schedule` changes.

| run | band σ | squeeze | band on linear | band after squeeze | largest β |
|---|---|---|---|---|---|
| 1. `compress0.1` | (0.34, 1.595], Dodson | 0.1 | t 100–350 (251 steps) | t 130–154 (25 steps) | 0.070 |
| 2. `compress0.1_dz` | (0.59, 1.90], ours | 0.1 | t 168–385 (218 steps) | t 210–231 (22 steps) | 0.077 |

For reference: compress0.25 is t 125–187 (63 steps) and compress0.25_dz t 203–256 (54 steps);
linear's largest β is 0.020.

## Code change (on main, pull first)
`diffusion/common.py` has two new entries in `SCHEDULES`. Nothing else changes: `make_scheduler`
already takes the custom branch for any name starting with `compress`, `train.py` takes its
`--schedule` choices from `SCHEDULES`, and `sample.py` / `gen_synth.py` read the schedule from the
checkpoint.

Checked: both schedules build with the step counts above; ᾱ is strictly decreasing and still ends
at 4e-5; the five existing compress schedules are unchanged.

## Each run
```bash
S=compress0.1            # then compress0.1_dz
RUN=runs/r2_width128_$S
mkdir -p $RUN
python -u tools/train_tf32.py --base 128 --subset configs/subset_2k_seed42.json --npz data/dermamnist_corrected_28.npz \
  --out $RUN --schedule $S --bs 128 --lr 1e-4 --warmup 500 --ema 0.9999 --epochs 4000 --seed 42 \
  --save_every 50 --ckpt_epochs 100,250,500,750,1000,1500,2000,2500,3000,3500,4000 2>&1 | tee -a $RUN/train.out
```
Then sample and score every checkpoint as before:
```bash
for e in 100 250 500 750 1000 1500 2000 2500 3000 3500 4000; do
  python diffusion/sample.py --ckpt $RUN/ckpt_ep$e.pt
done
python memorization/ratio.py $(ls -v $RUN/samples_ep*.npz) --subset configs/subset_2k_seed42.json
python memorization/ratio.py $(ls -v $RUN/samples_ep*.npz) --subset configs/subset_2k_seed42.json --demean
```
and make the 791-image set for the matched-2k classifier from the epoch-4000 checkpoint:
```bash
python tools/gen_synth.py --ckpt $RUN/ckpt_ep4000.pt --out synthetic_data/synthetic_sets_2k/${S/./} --counts 184,141,20,225,0,0,221
```
(`${S/./}` gives `compress01` and `compress01_dz`.)

## Send back
Per run: `train.out`, the `memorization*.csv` files, the grid PNGs, and the
`synthetic_data/synthetic_sets_2k/<name>/` folder. Push to your branch as before.

## Questions this answers
- Does the trend keep going? On Dodson's band, ×0.5 → ×0.25 took epoch-4000 memorization from
  61.1% to 38.1% (pixel). Does ×0.1 approach gap's 4.0%, or level off?
- Is skipping the band different from almost skipping it? compress0.1 still trains on and samples
  through the band, just in 25 steps; gap never trains on it.
- Does our band still do worse than Dodson's at a hard squeeze (52.1% vs 38.1% at ×0.25)? If so,
  that points again at σ 0.34–0.59, which only Dodson's band compresses.
- Check the sample grids before reading a low rate: with β up to 0.077 at the band edge, a drop in
  memorization could also be a drop in quality.
