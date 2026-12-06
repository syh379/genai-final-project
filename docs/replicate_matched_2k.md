# Replicating the matched-2k classifier runs

55 runs: 11 arms × 5 seeds. Results and figures are in
[results/README_matched_2k.md](../results/README_matched_2k.md).

## Data
- **Images:** `data/dermamnist_corrected_28.npz`, the corrected release from
  [DermaMNIST-C on Zenodo](https://zenodo.org/records/12739457) (not the original DermaMNIST).
  It's gitignored, so download it into `data/`. Split should be 8,215 / 573 / 1,227
  (md5 `96e2862980877d45d9cacb5c25de6950`).
- **2k subset:** `configs/subset_2k_seed42.json`. Its `indices` are 2,000 rows of the train split,
  the same images the DDPMs trained on. `--subset` keeps only those rows; val and test stay the
  full real splits.
- **Added images:** `synthetic_sets_2k/<arm>/images.npy` and `labels.npy`, 791 per arm
  (`[184, 141, 20, 225, 0, 0, 221]` per class). Fixed files, the same for every seed.

## Arms
| arm | flags on top of `--subset ... --seed S` | output |
|---|---|---|
| M1 real only | – | `runs/m1_2k/seedS` |
| M2 duplication | `--target_per_class 250` | `runs/m2_2k_dup/seedS` |
| M3 linear, cosine, sigmoid, gap, gamma1.5, gamma2.0, compress05, dupnoise, compress025, compress01, compress05_dz, compress025_dz, compress01_dz | `--synth_images synthetic_sets_2k/<arm>/images.npy --synth_labels synthetic_sets_2k/<arm>/labels.npy` | `runs/m3_2k/<arm>_seedS` |
| M4 gap, copies dropped | the M3 gap flags + `--synth_drop_flag synthetic_sets_2k/gap/flag_color.npy` | `runs/m4_2k/gap_seedS` |

Seeds: **42, 43, 44, 45, 46**. `--seed` sets `random`, NumPy and torch, so it controls weight
init, shuffling and augmentation. Everything else is C1's recipe in `classification/train_c1.py`.

## Run
```bash
pip install -r requirements.txt
mv runs/m1_2k runs/m2_2k_dup runs/m3_2k runs/m4_2k /somewhere/else/   # ours are committed; the script skips finished runs
bash classification/run_matched_2k.sh
python tools/figures_matched_2k.py
```
The script prints balanced acc, macro-F1 and accuracy per run; full metrics are in each
`results.json` under `test`. Our runs took about 6.5 min each on an M4 Pro (MPS), about 6 h for
all 55. `train_c1.py` uses CUDA if available, then MPS, then CPU.

## What to expect
- Ours ran on MPS, so CUDA won't match to the last digit. Compare arms with each other (paired by
  seed against M2), not against our exact numbers.
- The seed spread is about ±0.04 balanced acc, about the size of the gaps between arms. Check the
  direction (gap and gap-without-copies above duplication; linear, cosine, sigmoid, γ 2.0 and
  compress0.5 at duplication level), not exact values.
- To rebuild the noise control instead of using the committed one:
  `python tools/make_dupnoise.py` (reproduces it exactly).
