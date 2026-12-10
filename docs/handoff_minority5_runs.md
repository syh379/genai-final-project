# Handoff: DDPMs on the five minority classes

New experiment. So far every DDPM was trained on the 2k subset, so in full-set C3 the generator
had seen only a quarter of each rare class (df 25 of 102, vasc 29 of 118). This time the DDPM
trains on every training image of the five minority classes. Your part is the DDPM training,
the sampling and the synthetic sets. Another teammate will train the classifier on all 8,215 real
images plus those sets, so no classifier runs here.

Two DDPMs, each sampled at γ 1.0 and γ 2.0:

| run | schedule | sampling |
|---|---|---|
| `r2_width128_minority5` | linear | γ 1.0 and γ 2.0 |
| `r2_width128_minority5_compress0.1` | compress0.1 (Dodson band ×0.1) | γ 1.0 and γ 2.0 |

## 1. The dataset
All train images of akiec, bcc, bkl, df and vasc (classes 0, 1, 2, 3, 6); mel (4) and nv (5) are
left out. That is 1,885 images, class counts `[273, 448, 944, 102, 0, 0, 118]`. There is no
sampling, so no seed. Save it in the same format as `configs/subset_2k_seed42.json`:

```python
import json, numpy as np
d = np.load("data/dermamnist_corrected_28.npz"); l = d["train_labels"][:, 0]
idx = np.flatnonzero(np.isin(l, [0, 1, 2, 3, 6]))
json.dump({"npz": "data/dermamnist_corrected_28.npz", "seed": None, "size": len(idx),
           "class_counts": np.bincount(l[idx], minlength=7).tolist(),
           "full_train_counts": np.bincount(l, minlength=7).tolist(), "indices": idx.tolist()},
          open("configs/subset_minority5.json", "w"), indent=1)
```
Check: size 1885, class_counts `[273, 448, 944, 102, 0, 0, 118]`. Commit it with the runs.

## 2. One small code change
**`diffusion/sample.py`** samples 100 of every class. The model never sees mel or nv, so those
200 samples would be junk and would drag the memorization rate down. Add a `--classes` argument
(default all seven) and build `labels` from it, so `--classes 0,1,2,3,6` gives 500 samples. With
the default it must behave exactly as now. (`tools/gen_synth.py` already has `--gamma`.)

## 3. Train
Same recipe as every width-128 run; only `--subset` and `--schedule` change. 1,885 images is
15 steps per epoch, so 60k steps instead of 64k; keep 4000 epochs so the checkpoints line up.
About 6 h each on an A5000, and the two can run in parallel on the two GPUs.
```bash
S=linear; RUN=runs/r2_width128_minority5               # then S=compress0.1; RUN=runs/r2_width128_minority5_compress0.1
mkdir -p $RUN
python -u tools/train_tf32.py --base 128 --subset configs/subset_minority5.json --npz data/dermamnist_corrected_28.npz \
  --out $RUN --schedule $S --bs 128 --lr 1e-4 --warmup 500 --ema 0.9999 --epochs 4000 --seed 42 \
  --save_every 50 --ckpt_epochs 100,250,500,750,1000,1500,2000,2500,3000,3500,4000 2>&1 | tee -a $RUN/train.out
```

## 4. Memorization curves, γ 1.0 and γ 2.0
Every checkpoint, both γ, scored against the minority subset (not the 2k one). γ 2.0 goes in its
own folder, like `r2_width128_gamma2.0`:
```bash
SUB=configs/subset_minority5.json
mkdir -p ${RUN}_gamma2.0
for e in 100 250 500 750 1000 1500 2000 2500 3000 3500 4000; do
  python diffusion/sample.py --ckpt $RUN/ckpt_ep$e.pt --classes 0,1,2,3,6
  python diffusion/sample.py --ckpt $RUN/ckpt_ep$e.pt --classes 0,1,2,3,6 --gamma 2.0 --out ${RUN}_gamma2.0/samples_ep$e.npz
done
python memorization/ratio.py $(ls -v $RUN/samples_ep*.npz) --subset $SUB
python memorization/ratio.py $(ls -v $RUN/samples_ep*.npz) --subset $SUB --demean
G=${RUN}_gamma2.0
python memorization/ratio.py $(ls -v $G/samples_ep*_g2.0.npz) --subset $SUB --out $G/memorization.csv
python memorization/ratio.py $(ls -v $G/samples_ep*_g2.0.npz) --subset $SUB --demean --out $G/memorization_demean.csv
```
(sample.py appends `_g2.0` to the file name itself.) If time is
short, γ 2.0 at epoch 4000 alone is the minimum; the full γ 2.0 curve is nice to have.

**γ on compress0.1:** the scheduler scales the noise wherever its own σ is in (0.34, 1.595]. On
linear that is 251 steps (t 100–350); on compress0.1 it is only the 25 squeezed steps
(t 130–154). So γ 2.0 touches 10× fewer steps on compress0.1 and should do less there. That is
expected; don't change anything for it, just keep it in mind when reading the numbers.

## 5. Synthetic sets for the classifier
From the epoch-4000 checkpoint of each run, at each γ: four sets. Use gen_synth's default counts,
which are C2's/C3's fill to 1,000 per class, `[727, 552, 56, 898, 0, 0, 882]` = 3,115 images,
all in the five classes this DDPM learned. Flag against the minority subset:
```bash
SY=synthetic_data/synthetic_sets_minority5
for g in 1.0 2.0; do
  python tools/gen_synth.py --ckpt runs/r2_width128_minority5/ckpt_ep4000.pt --subset $SUB --gamma $g --out $SY/linear_g$g
  python tools/gen_synth.py --ckpt runs/r2_width128_minority5_compress0.1/ckpt_ep4000.pt --subset $SUB --gamma $g --out $SY/compress01_g$g
done
```

## Send back
Per DDPM run: `train.out`, `config.json`, the `memorization*.csv` files and grids for both γ, and
the sample arrays. The four `synthetic_data/synthetic_sets_minority5/` folders (images, labels, flags,
summary.json, grid), which are what the classifier will use. Push to your branch as before,
together with the subset json and the sample.py change.

## Questions this answers
- With 4× more images per rare class (df 102 vs 25), does the DDPM memorize less than the 2k runs
  at the same epoch? Compare against linear (90.1% pixel at epoch 4000) and compress0.1 (22.4%).
  Note that the five classes are scored together here, while the 2k runs include mel and nv.
- Do compress0.1 and γ 2.0 still lower memorization on this data?
- Check the γ 2.0 grids before reading a low rate as less copying: on the 2k runs γ 2.0 cut
  memorization to 5% and it was worth confirming the images were still lesions.
