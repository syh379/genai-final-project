# Handoff: custom β schedule and γ noise runs

Pull `main` first. Run everything from the repo root.

## What's new
- `--schedule compress0.5` (train time): a linear schedule resampled so the model spends half as many steps in the middle-noise band (251 → 126 steps).
- `--gamma g` (sample time): scales the sampling noise by g inside the band. `--gamma 1` (default) is the normal sampler.
- Band: σ = √((1−ᾱ)/ᾱ) in (0.34, 1.595]. On the linear schedule this is exactly t = 100–350, the same window as our gap run.

## 1. Train compress0.5 (~7 h on an A5000)
```bash
RUN=runs/r2_width128_compress0.5
mkdir -p $RUN
python -u tools/train_tf32.py --base 128 --subset configs/subset_2k_seed42.json --npz data/dermamnist_corrected_28.npz \
  --out $RUN --schedule compress0.5 --bs 128 --lr 1e-4 --warmup 500 --ema 0.9999 --epochs 4000 --seed 42 \
  --save_every 50 --ckpt_epochs 100,250,500,750,1000,1500,2000,2500,3000,3500,4000 2>&1 | tee -a $RUN/train.out
```
It's resumable: rerun the same command after a crash.

## 2. Sample and score it
```bash
for e in 100 250 500 750 1000 1500 2000 2500 3000 3500 4000; do
  python diffusion/sample.py --ckpt $RUN/ckpt_ep$e.pt
done
python memorization/ratio.py $(ls -v $RUN/samples_ep*.npz) --subset configs/subset_2k_seed42.json
python memorization/ratio.py $(ls -v $RUN/samples_ep*.npz) --subset configs/subset_2k_seed42.json --demean
```

## 3. γ sweep (sampling only, on the existing linear width-128 epoch-4000 checkpoint)
```bash
CK=runs/r2_width128/ckpt_ep4000.pt
G=runs/r2_width128/gamma_sweep
mkdir -p $G
for g in 0.8 1.2 1.5 2.0; do
  python diffusion/sample.py --ckpt $CK --gamma $g --out $G/samples_ep4000.npz
done
python memorization/ratio.py $(ls -v $G/samples_ep4000_g*.npz) --subset configs/subset_2k_seed42.json --out $G/memorization.csv
python memorization/ratio.py $(ls -v $G/samples_ep4000_g*.npz) --subset configs/subset_2k_seed42.json --demean --out $G/memorization_demean.csv
```
- Each file is saved as `samples_ep4000_g{g}.npz`. The γ = 1 baseline is the existing `runs/r2_width128/samples_ep4000.npz`.
- Keep γ samples in `gamma_sweep/`. The scripts that glob `samples_ep*.npz` in a run folder can't parse the `_g` suffix.
- Add `--n_per_class 20` for a quick first pass.

## Not ready yet
Don't run these yet:
- a second custom schedule (`make_scheduler` only recognises `compress0.5` by name);
- the `"smooth"` spike type;
- global γ (the band can't be set from `sample.py`);
- γ synthetic sets (`tools/gen_synth.py` has no `--gamma`);
- the timestep dip.

Send back `train.out`, the `memorization*.csv` files and the grid PNGs.
