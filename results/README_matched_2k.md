# Matched-2k classifier runs

The full-set C3 runs train the classifier on all 8,215 real images, while the DDPMs only saw the
2k subset, so synthetic data can't add much there. Here the classifier trains on the same 2k
subset the DDPMs saw (`configs/subset_2k_seed42.json`), and the rare classes are filled to 250
per class, adding `[184, 141, 20, 225, 0, 0, 221]` = 791 images. That's the same added-to-real
ratio per class as C3 (df 9.0× vs 8.8×, vasc 7.6× vs 7.5×).

Everything else is C1's recipe (`classification/train_c1.py`), 5 seeds (42–46), validation and
test entirely real. Runs on an M4 Pro (MPS).

## Results (test, mean ± sd over 5 seeds)

| arm | added set: copies (colour-inv.) | balanced acc | macro-F1 | AUC | acc | recall akiec / df / vasc |
|---|---|---|---|---|---|---|
| M1 2k real only | – | 0.357 ± 0.055 | 0.371 ± 0.045 | 0.910 | 0.808 | 0.25 / 0.00 / 0.22 |
| M2 + duplicated real | – | 0.449 ± 0.039 | 0.418 ± 0.014 | 0.919 | 0.801 | 0.42 / 0.30 / 0.67 |
| M3 + linear | 99.2% | 0.424 ± 0.059 | 0.403 ± 0.055 | 0.914 | 0.797 | 0.41 / 0.12 / 0.67 |
| M3 + cosine | 100% | 0.465 ± 0.048 | 0.428 ± 0.066 | 0.911 | 0.803 | 0.32 / 0.28 / 0.69 |
| M3 + sigmoid | 98.0% | 0.444 ± 0.059 | 0.431 ± 0.050 | 0.919 | 0.809 | 0.32 / 0.28 / 0.64 |
| M3 + gap | 24.7% | 0.484 ± 0.037 | **0.453 ± 0.027** | **0.924** | 0.809 | 0.37 / 0.35 / 0.80 |
| M4 + gap, copies dropped (596) | 0% | **0.507 ± 0.040** | 0.452 ± 0.036 | 0.916 | 0.796 | 0.30 / 0.42 / 0.85 |

Paired by seed against M2 (duplication):

| arm | Δ balanced acc | wins | p | Δ macro-F1 | wins | p |
|---|---|---|---|---|---|---|
| linear | −0.024 | 1/5 | 0.43 | −0.015 | 2/5 | 0.54 |
| cosine | +0.016 | 2/5 | 0.50 | +0.010 | 2/5 | 0.74 |
| sigmoid | −0.005 | 3/5 | 0.85 | +0.013 | 3/5 | 0.61 |
| gap | +0.036 | 4/5 | 0.20 | +0.036 | 4/5 | 0.05 |
| gap, copies dropped | +0.058 | 4/5 | 0.16 | +0.035 | 4/5 | 0.16 |

- The three schedules that memorize (linear, cosine, sigmoid: 98–100% copies) are within noise
  of plain duplication. Changing the schedule alone doesn't make the samples more useful.
- Only gap beats duplication, in 4 of 5 seeds, and its non-copies alone do at least as well.
- This reverses full-set C3, where gap was worst, which fits the generator-sees-less-than-the-
  classifier explanation.
- Each gain is about one sd. Suggestive, not significant at 5 seeds; df has only 8 test images.

![utility vs memorization](figures/matched_2k_utility_vs_memorization.png)

Points near 100% are nudged ±1.5 on x so they don't overlap.

![noise band per schedule](figures/matched_2k_schedules_noise_band.png)

The band is defined in noise level, σ = √((1−ᾱ)/ᾱ) ∈ (0.34, 1.595], which is the horizontal
stripe ᾱ ∈ [0.282, 0.896) for every schedule. Each schedule crosses it at different timesteps:
linear t 100–350 (251 steps), cosine t 202–639 (438), sigmoid t 257–505 (249). Gap uses the
linear schedule and samples through the band, but never trains on it. Time spent in the band
doesn't separate the three schedules that memorize (cosine spends 1.7× as many steps there as
sigmoid, and both end up 97–100% copies); training on the band at all is what separates gap.

## Files

- `synthetic_sets_2k/{linear,cosine,gap}/`: the first n images per class of `synthetic_sets/`
  (CUDA, seed 0), with their `flag_color.npy`.
- `synthetic_sets_2k/sigmoid/`: generated on MPS from Varun's sigmoid epoch-4000 checkpoint with
  `tools/gen_synth.py --counts 184,141,20,225,0,0,221 --bs 128`, seed 0. Not bit-identical to a
  CUDA set. 62.0% pixel / 98.0% colour-invariant copies.
- `runs/m1_2k`, `m2_2k_dup`, `m3_2k`, `m4_2k`: `results.json` per run.
- Rerun: `bash classification/run_matched_2k.sh` (skips finished runs);
  figures: `python tools/figures_matched_2k.py`.
