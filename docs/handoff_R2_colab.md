# Member 2: linear DDPM baseline

**From:** Cady (Member 2) · **Updated:** Nov 18, 2026 · **Branch:** `member2-ddpm-baseline`

## TL;DR

R2 is done. The linear class-conditional DDPM on the fixed 2k subset memorizes **45% of samples by epoch 4,000** (75% with the colour-invariant metric), and it's still rising. It ran on a Mac (M4 Pro) in 14.2 h of training plus 4.5 h of sampling. Results are in `results/linear_2k/`.

A 70-image positive control and a schedule comparison on it (linear vs cosine vs skipping t=100–350) are below too. The Colab notebook is still the way to run anything bigger.

## What's in the repo

| Path | What it does |
|---|---|
| `configs/subset_2k_seed42.json` | The fixed stratified 2,000-image subset (indices into the DermaMNIST-C train split). **Use this, don't regenerate.** Class counts `[66, 109, 230, 25, 249, 1292, 29]` |
| `configs/subset_70_pc10_seed42.json` | 10 images per class, used for the positive control |
| `diffusion/train.py` | Trains the DDPM. Resumable (`last.pt` every 50 epochs); saves EMA checkpoints `ckpt_ep{N}.pt` at 100, 250, 500, 1k, 1.5k, 2k, 3k, 4k epochs; logs `log.csv` |
| `diffusion/sample.py` | 100 samples/class from a checkpoint with full 1,000-step DDPM sampling → `samples_ep{N}.npz` (uint8 `(700,28,28,3)` + labels) and a grid PNG |
| `diffusion/plot_loss.py` | Loss vs optimizer step with epoch axis |
| `memorization/ratio.py` | Memorization ratio: fraction of samples whose nearest training image (pixel L2) is < 1/3 the distance of the second nearest. Per-class breakdown, nearest-neighbour pair images, curve over checkpoints. `--demean` ignores overall colour shifts |
| `memorization/compare.py` | Plots memorization curves for several runs |
| `diffusion/run_r2.sh` | Runs R2 end to end on a local machine. Safe to rerun: resumes training and skips checkpoints already sampled |
| `diffusion/colab_baseline.ipynb` | Colab driver for all of the above |
| `results/` | Results so far (below) |

**Model and training setup (do not change for R2):** diffusers `UNet2DModel` with 64 base channels, channel multipliers (1, 2, 2, 2), attention at 16×16, 7 class embeddings; 9.0M parameters. `DDPMScheduler` with 1,000 steps and a linear β schedule; ε-prediction MSE loss. AdamW at LR 1e-4 with 500-step warmup, gradient clipping at 1.0, EMA 0.9999 (with warmup), batch size 128, seed 42. Images go from 28×28 to 32×32 by padding 2 px of black on each side, and are cropped back after sampling. No data augmentation, because flips would hide copies from the pixel-space metric.

## Results so far

### Data

`dermamnist_corrected_28.npz` from [Zenodo](https://zenodo.org/records/12739457) has **8,215 / 573 / 1,227** train/val/test images, not the 8,208 / 575 / 1,232 written in our proposal. Full train class counts: `[273, 448, 944, 102, 1021, 5309, 118]`.

### Memorization metric sanity checks (`results/memorization_sanity/check.csv`)

700 fake "samples" were scored against the 2k subset:

| Fake samples | Flagged |
|---|---|
| Exact copies of training images | 100% |
| Real test-split images (unseen) | 0% |
| Uniform noise | 0% |
| Horizontally flipped copies | 0% (pixel metric is not flip-invariant) |

The 1/3 threshold is strict on DermaMNIST because the images look alike: the median nearest-other-training-image distance is only 3.45 (L2, pixels in [0, 1]). Copies with added Gaussian noise are flagged 100% / 99.9% / 97% / 23% at σ = 1 / 2 / 4 / 8 (out of 255). **The metric catches near-exact copies, not loose ones.**

### Positive control: 70 images, 5,000 epochs (`results/pos_control_70/`)

Same model and settings, trained on 10 images per class (batch 70, so 1 step per epoch) on an Apple M4 Pro. Training took 33 min (0.40 s/step). Sampling 140 images per checkpoint took about 4 min each.

| Epoch | Memorization ratio | Train images copied | Nearest neighbour is from the sample's class | Median d1/d2 |
|---|---|---|---|---|
| 250 | 0.0% | 0/70 | – | – |
| 500 | 0.0% | 0/70 | – | – |
| 1,000 | 0.0% | 0/70 | 53% | 0.90 |
| 2,000 | 2.9% | 4/70 | 72% | 0.81 |
| 3,000 | 12.9% | 15/70 | 88% | 0.65 |
| 5,000 | **39.3%** | **39/70** | **99%** | 0.38 |

![memorization curve](../results/pos_control_70/memorization.png)

Most-memorized samples at epoch 5,000 (top row: generated; bottom row: nearest training image):

![nearest neighbours](../results/pos_control_70/samples_ep5000_nn.png)

**Takeaways**
- The pipeline (crop alignment, EMA sampling, class conditioning, metric) detects memorization when it is present.
- Memorization starts late. Even with 70 images, nothing is flagged until about 2,000 epochs, and the curve has not plateaued at 5,000.

### Schedule comparison on the positive control (`results/pc70_cosine/`, `results/pc70_gap/`)

Same setup as above with only the schedule changed. Cosine is `--schedule cosine`. Gap is linear with `--skip 100,350`, so training never sees t=100–350; sampling is unchanged.

| Epoch | Linear (pixel) | Cosine (pixel) | Gap (pixel) | Linear (colour-inv.) | Cosine (colour-inv.) | Gap (colour-inv.) |
|---|---|---|---|---|---|---|
| 1,000 | 0% | 2.1% | 0% | 0% | 15.0% | 0% |
| 2,000 | 2.9% | 2.9% | 0.7% | 47.9% | 51.4% | 9.3% |
| 3,000 | 12.9% | 2.1% | 7.9% | 84.3% | 71.4% | 53.6% |
| 5,000 | 39.3% | 5.0% | 28.6% | 100% | 91.4% | 87.9% |

![schedule comparison](../results/memorization_compare.png)

- Cosine only looks clean on the pixel metric. Its samples are training images with a colour cast, which pixel L2 misses. With the mean colour removed, it memorizes about as much as linear. That version still flags 0% of real test/val images, so report both.
- Skipping t=100–350 delays memorization but doesn't stop it.
- One seed and 140 samples per point, so differences under ~10 pp are noise.

### R2: linear baseline, 2k images, 4,000 epochs (`results/linear_2k/`)

Settings as above, run with `diffusion/run_r2.sh`. Checkpoints at 100, 250, 500, 750, 1k, 1.5k, 2k, 2.5k, 3k, 3.5k, 4k; 700 samples each (100 per class, seed 0, 1,000 steps).

| Epoch | ≤750 | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 | 3,500 | 4,000 |
|---|---|---|---|---|---|---|---|---|
| Pixel | 0% | 0.6% | 2.1% | 10.0% | 18.1% | 29.1% | 39.0% | **45.0%** |
| Colour-invariant | 0% | 1.0% | 6.3% | 22.1% | 42.1% | 56.6% | 69.1% | **75.1%** |
| Train images copied (pixel) | 0 | 4 | 15 | 60 | 113 | 159 | 211 | 237 |

Per class at 4k (pixel): 50 / 42 / 46 / 40 / 57 / 41 / 39%.

![R2 memorization](../results/linear_2k/memorization.png)

![R2 nearest neighbours](../results/linear_2k/samples_ep4000_nn.png)

- I expected close to 0% here, given 30× more data than the control. It memorizes a lot instead, and every class is affected, not just the rare ones. Class 5 (nv, the biggest) starts last.
- The top matches are pixel-for-pixel copies. Against the 2k subset, both metrics flag 0% of test/val images.
- 700 samples per point, so about ±2 pp. One seed.
- Compute: Apple M4 Pro (MPS), 14.2 h training (0.80 s/step average, slower on battery), 4.5 h sampling (about 2 s per image).

## Running on Colab

1. **Get access.** The repo is private. Create a GitHub fine-grained token with read access to `syh379/genai-final-project`. You need to be a collaborator; ask Cady to add you if you aren't. In Colab, add the token as a secret named `GITHUB_TOKEN` (key icon in the left sidebar) and enable notebook access.
2. **Open the notebook.** In Colab, use File → Open notebook → GitHub, tick "include private repos", and pick `diffusion/colab_baseline.ipynb` on branch `member2-ddpm-baseline`.
3. **Pick a GPU.** Runtime → Change runtime type → GPU (T4 is fine; L4/A100 are faster).
4. **Run the setup cells.** They mount Drive, clone the repo, install diffusers, and download the dataset to `MyDrive/genai-final-project/data`. `huggingface-hub` is pinned below 2; without that pin, diffusers' import breaks Colab's preinstalled transformers.
5. **R1 timing cell (~5 min).** Note the printed `s/step` for batch 128. Multiply by 64,000 to get R2's training time.
6. **R2 training cell.** Writes to `MyDrive/genai-final-project/runs/linear_2k/`. **If Colab disconnects, rerun the setup cells and then this cell; it resumes from the last 50-epoch save.** Keep the tab active on the free tier.
7. **R3 sampling cell.** Samples every checkpoint not yet sampled, 700 images each at 1,000 steps. You can run it after R2 finishes, or rerun it as checkpoints appear.
8. **Last two cells.** Plot the loss curve and compute both memorization curves.

**Rough time (to be confirmed by R1):**

| GPU | R2 (64k steps) | R3 (8 checkpoints × 700 samples) |
|---|---|---|
| T4 | ~3–5 h | ~1–2 h |
| L4 | ~1.5–2.5 h | ~0.5–1 h |
| A100 | ~1 h | < 0.5 h |

**Do not** change the subset, batch size, LR or epochs, and do not add `--schedule cosine` to this run. The cosine and noise-skip runs later must match these settings exactly. If you need to restart from scratch, use a new `--out` directory; reusing one resumes the old run.

## What to send back

Share the run folder on Drive (checkpoints are about 36 MB each), or at minimum:

- `config.json`, which records the GPU name, parameter count and settings
- `log.csv`, which has per-epoch loss and cumulative training seconds (used for the compute section)
- `loss.png`, `memorization.png`, `memorization.csv`, `memorization_demean.png`, `memorization_demean.csv`
- `samples_ep*.npz`, `samples_ep*.png`, `samples_ep*_nn.png`, `samples_ep*_nn_demean.png`
- The GPU type and Colab tier, R1's `s/step`, and the sampling times printed by `sample.py`. Also note any disconnects and resumes.

## Next

- Figure out the cosine colour cast before running cosine at full scale.
- R2 memorizes clearly, so cosine and gap can run at the same 2k setting. Each is about 19 h on the Mac, so a GPU is better.
- Varun's width-128 run uses the same checkpoints and can be compared row by row.
