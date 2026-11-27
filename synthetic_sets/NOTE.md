# Synthetic DermaMNIST-C sets for the classifier runs

**From:** Varun · **Date:** 2026-11-27 · **For:** Nandini

Three class-labelled synthetic sets, one per noise-schedule variant of our width-128 DDPM.
These are the exact sets used for our C3/C4 results, not a regeneration — see "Provenance".

## Files, per folder (`linear/`, `cosine/`, `gap/`)

| file | what it is |
|---|---|
| `images.npy` | `(3115, 28, 28, 3)` `uint8`, values 0–255, RGB |
| `labels.npy` | `(3115,)` `int64`, the class each image was **generated for** |
| `flag_pixel.npy` | `(3115,)` `bool`, True = flagged as a near-copy of a training image, pixel L2 |
| `flag_color.npy` | `(3115,)` `bool`, same but colour-invariant (per-image mean removed) |
| `summary.json` | checkpoint, sampler settings, per-class counts, flagged counts |
| `grid.png` | contact sheet, 8 samples per class |

`images.npy` and `labels.npy` are index-aligned: `labels[i]` is the class of `images[i]`.
Rows are sorted by class, so each class is one contiguous block. No folders are needed to
separate the classes — filter on `labels`.

```python
import numpy as np
x = np.load("linear/images.npy")          # (3115, 28, 28, 3) uint8
y = np.load("linear/labels.npy")          # (3115,) int64
akiec = x[y == 0]                         # 727 images
clean = x[~np.load("linear/flag_color.npy")]   # drop near-copies (this is what C4 does)
```

## Class mapping

| label | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| name | akiec | bcc | bkl | df | mel | nv | vasc |

## Per-class counts (identical in all three sets)

| akiec | bcc | bkl | df | mel | nv | vasc | total |
|---|---|---|---|---|---|---|---|
| 727 | 552 | 56 | 898 | 0 | 0 | 882 | **3,115** |

These are exactly the counts needed to top every class up to 1,000 images against the real
DermaMNIST-C training split (`[273, 448, 944, 102, 1021, 5309, 118]`). `mel` (1,021) and
`nv` (5,309) already exceed 1,000, so they get nothing. The same counts are what the
oversampling baseline duplicates, so synthetic-vs-duplication is a like-for-like comparison.

## Provenance

All three from the **epoch-4,000** checkpoint of a 35,749,891-parameter class-conditional
`UNet2DModel` (width 128), trained on the fixed 2,000-image subset
`configs/subset_2k_seed42.json`, seed 42.

| set | checkpoint | training schedule | sampling schedule |
|---|---|---|---|
| `linear` | `runs/r2_width128/ckpt_ep4000.pt` | linear | linear |
| `cosine` | `runs/r2_width128_cosine/ckpt_ep4000.pt` | cosine (`squaredcos_cap_v2`) | **cosine** |
| `gap` | `runs/r2_width128_gap/ckpt_ep4000.pt` | linear, training timesteps skipped `[100, 350]` | linear, **all 1,000 steps** |

Sampler for all three: full 1,000-step `DDPMScheduler` reverse process, sampling **seed 0**,
batch 350, class labels passed throughout.

The sampling scheduler is read from each checkpoint's own stored config, so the cosine model
is sampled with cosine. The gap model's skip applies to **training only** — it is sampled
normally over all 1,000 timesteps.

## One thing worth knowing before you use these

These models memorize heavily. At epoch 4,000 the fraction of generated images that are
near-copies of a training image is:

| set | pixel L2 | colour-invariant |
|---|---|---|
| linear | 89.3% | 99.2% |
| cosine | 96.5% | 99.97% |
| gap | 7.0% | 26.6% |

(measured on these exact 3,115-image sets; the per-image flags are in `flag_*.npy`)

So for `linear` and `cosine`, dropping the flagged images leaves almost nothing — in our C4
runs only 24 and 1 images survived out of 3,115. `gap` is the only set with a usable
remainder (2,288). If you want augmentation that is not effectively duplication of real
images, `gap` is the one to use.

## Checks run before sending

Per-class counts match the table above in all three sets; `labels` are sorted and
index-aligned with `images`; **zero blank or degenerate images** (per-image pixel std
12.3–71.4, no image below 1.0); dtype `uint8`, shape `(3115, 28, 28, 3)`, range 0–255.
